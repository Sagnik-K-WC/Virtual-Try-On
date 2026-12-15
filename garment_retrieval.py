"""Catalog retrieval with optional LLM planning and local CLIP reranking."""
import os, json, re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from PIL import Image
import gradio as gr
from recommendations import inspect_garment, PAIRS

DATASET = 'benitomartin/fashion-product-images-small-384x512'
COLORS = {'navy':['Navy Blue'], 'cream':['Cream','Off White','Beige'], 'ecru':['Cream','Off White'], 'beige':['Beige'], 'stone':['Beige'], 'charcoal':['Grey'], 'grey':['Grey'], 'black':['Black'], 'white':['White'], 'olive':['Olive'], 'tan':['Tan','Brown'], 'brown':['Brown'], 'burgundy':['Burgundy','Maroon'], 'dark denim':['Navy Blue','Blue'], 'dark indigo':['Navy Blue','Blue'], 'light':['Light Blue','Blue'], 'blue':['Blue']}
TYPES = ['Trousers','Jeans','Shirts','Tshirts','Tops','Skirts','Jackets','Sweatshirts']
PALETTE = sorted({c for values in COLORS.values() for c in values})

def request_json(url, payload=None, headers=None):
    h={'User-Agent':'VTO-Studio/2.0', **(headers or {})}
    if payload is not None: h['Content-Type']='application/json'
    with urlopen(Request(url, data=json.dumps(payload).encode() if payload is not None else None, headers=h), timeout=45) as r:
        return json.load(r)

@lru_cache(maxsize=1)
def clip_model():
    from transformers import CLIPModel, CLIPProcessor
    import torch
    device='cuda' if torch.cuda.is_available() else 'cpu'
    name='openai/clip-vit-base-patch32'
    return CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name), device

def similarities(images, prompts):
    import torch
    model, processor, device=clip_model()
    batch=processor(text=prompts, images=images, return_tensors='pt', padding=True)
    with torch.inference_mode():
        return (model(**{k:v.to(device) for k,v in batch.items()}).logits_per_image / model.logit_scale.exp()).cpu().tolist()

def plan(color, category, occasion, style, budget, fit):
    key=os.getenv('OPENAI_API_KEY','').strip()
    if key:
        try:
            prompt=f'Uploaded garment: {color} {category}. Occasion: {occasion}; style: {style}; budget: {budget}; fit: {fit}. Return JSON object with looks: exactly 3 complementary garments, each with type from {TYPES}, color from {PALETTE}, and reason (short). Do not claim prices. Recommend complementary categories, not the same garment.'
            data=request_json('https://api.openai.com/v1/chat/completions', {'model':os.getenv('FASHION_LLM_MODEL','gpt-4o-mini'),'messages':[{'role':'user','content':prompt}], 'response_format':{'type':'json_object'}}, {'Authorization':'Bearer '+key})
            looks=json.loads(data['choices'][0]['message']['content'])['looks']
            if len(looks)!=3 or any(x['type'] not in TYPES or x['color'] not in PALETTE or not isinstance(x['reason'],str) for x in looks): raise ValueError('Invalid plan')
            return looks,'LLM stylist'
        except Exception as e: status=f'Rule-based stylist (LLM unavailable: {type(e).__name__})'
    else: status='Rule-based stylist (no API key configured)'
    looks=[]
    for pair, reason in PAIRS.get(color,PAIRS['grey']):
        colors=next((v for k,v in COLORS.items() if k in pair),['Blue'])
        kind='Jeans' if 'denim' in pair else 'Trousers'
        if category in ['Trousers','Jeans','Skirts']: kind='Shirts' if occasion=='Formal / Work' else 'Tshirts'
        elif occasion=='Formal / Work' and kind=='Jeans': kind='Trousers'
        elif style=='Streetwear' and occasion!='Formal / Work': kind='Jeans'
        looks.append(dict(type=kind,color=colors[0],reason=reason))
    return looks,status

def fetch(look, occasion, style, fit, collection):
    def q(s): return "'"+s.replace("'","''")+"'"
    where='"articleType" = '+q(look['type'])+' AND "baseColour" = '+q(look['color'])
    if collection in ["Men's","Women's"]: where+=' AND "gender" = '+q('Men' if collection=="Men's" else 'Women')
    url='https://datasets-server.huggingface.co/filter?'+urlencode(dict(dataset=DATASET,config='default',split='train',where=where,length=30))
    rows=request_json(url)['rows']
    def metadata(row):
        name=str(row.get('productDisplayName','')).lower()
        return 2*(fit.lower() in name)+2*(occasion=='Formal / Work' and row.get('usage')=='Formal')+2*(style=='Streetwear' and any(w in name for w in ['cargo','oversized','relaxed']))
    candidates=[]
    for entry in sorted(rows,key=lambda e:metadata(e['row']),reverse=True)[:8]:
        row=entry['row']; asset=row.get('image')
        if not isinstance(asset,dict) or not asset.get('src'): continue
        try:
            with urlopen(asset['src'],timeout=12) as r: im=Image.open(BytesIO(r.read())).convert('RGB')
            candidates.append((im,row,metadata(row)))
        except Exception: continue
    return candidates

def recommend_with_images(garment, occasion, style, budget, fit, collection):
    info=inspect_garment(garment); color=info['color']; notes=[]
    try:
        scores=similarities([Image.open(garment).convert('RGB')],['a product photo of '+t for t in TYPES])[0]
        category=TYPES[max(range(len(scores)),key=scores.__getitem__)]; vision='CLIP category estimate: '+category
    except Exception as e: category='Shirts'; vision='Category assumed to be Shirts (CLIP unavailable: '+type(e).__name__+')'
    looks,stylist=plan(color,category,occasion,style,budget,fit)
    def safe(look):
        try: return fetch(look,occasion,style,fit,collection),None
        except Exception as e: return [],type(e).__name__+': '+str(e)[:180]
    with ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(safe,looks))
    gallery=[]; choices=[]; summary=f'### Personalized fashion brief\n**{color.title()} · {category} · {occasion} · {style} · {fit}**\n\nBudget preference: {budget} (catalog prices unavailable).\n\n'
    for i,(look,(candidates,error)) in enumerate(zip(looks,results),1):
        label=f"{look['color']} {look['type']}"; choices.append(label)
        summary+=f"**{i}. {label}** — {look['reason']}\n\n"
        if not candidates: notes.append(f'{label}: {error or "no matching catalog images"}'); continue
        try:
            prompt=f"a fashion product photo of {label}, {fit} fit, {style} style, suitable for {occasion}"
            scores=similarities([x[0] for x in candidates],[prompt]); index=max(range(len(candidates)),key=lambda j: scores[j][0]+.015*candidates[j][2]); mode='CLIP + metadata'
        except Exception as e: index=max(range(len(candidates)),key=lambda j:candidates[j][2]); mode='Metadata fallback'; notes.append(f'{label}: CLIP ranking unavailable ({type(e).__name__})')
        im,row,_=candidates[index]; gallery.append((im,f"{label} — {row.get('productDisplayName',label)} | {mode}"))
    status=f'**Vision:** {vision}\n\n**Planning:** {stylist}\n\n**Retrieval:** {len(gallery)}/3 Hugging Face catalog images.\n\n'+'\n\n'.join(notes)
    return summary,gr.Dropdown(choices=choices,value=choices[0],interactive=True),f'Detected dominant color: **{color.title()}**',gallery,status
