from pathlib import Path
import torch,zipfile
for folder,key in [('output_resnet50','r50'),('output_H100_resnet100_ref','ref101')]:
 for prefix in ['best','final']:
    p=next(Path('..',folder).glob('*/checkpoints/'+prefix+'_*.pth'))
    try:
        ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
        print(key,prefix,ck.keys(),ck.get('model_options'),ck.get('epoch'),flush=True)
        with zipfile.ZipFile(p) as z:
            for i,t in enumerate(ck['model_state_dict'].values()):
                if z.read(f'{p.stem}/data/{i}')!=t.numpy().tobytes():raise ValueError(i)
        torch.save({k:ck[k] for k in ['model_arch','model_options','model_state_dict','epoch']},key+'.pt')
        print('verified',key,prefix,flush=True)
        break
    except Exception as e: print(str(e)[:250],flush=True)
