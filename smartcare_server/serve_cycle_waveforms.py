"""Local waveform gallery with allowlisted original-audio byte-range streaming."""
import argparse,json,os,hashlib,threading
from functools import lru_cache
from typing import Literal
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,RedirectResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import soundfile as sf

FOLDER='normal_cycle_waveforms_20261208'


def create_app(data_root):
    root=Path(data_root)/'outputs';folder=root/FOLDER
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    sources={r['id']:Path(r['original_path']) for r in manifest['files']}
    entries={r['id']:r for r in manifest['files']}
    cache=root/'normal_cycle_stage_audio_20261208';cache.mkdir(exist_ok=True)
    locks={};lock_guard=threading.Lock()
    app=FastAPI()

    @lru_cache(maxsize=110)
    def stage_data(source_id,labels):
        path=entries[source_id].get('predicted_data_url') if labels=='predicted' else entries[source_id]['data_url']
        if not path:raise HTTPException(404,'Predicted intervals not available')
        data=json.loads((folder/path).read_text(encoding='utf8'))
        return data['lanes'],data['availability']

    @app.get('/')
    def home():return RedirectResponse('/'+FOLDER+'/index.html')

    @app.api_route('/'+FOLDER+'/audio/{source_id}',methods=['GET','HEAD'])
    def audio(source_id:str):
        path=sources.get(source_id)
        if path is None or not path.is_file():raise HTTPException(404,'Original audio not found')
        media='audio/flac' if path.suffix.lower()=='.flac' else 'audio/mpeg'
        return FileResponse(path,media_type=media,filename=path.name,content_disposition_type='inline')

    @app.api_route('/'+FOLDER+'/stage-audio/{source_id}/{stage}/{segment}',methods=['GET','HEAD'])
    def stage_audio(source_id:str,stage:str,segment:int,labels:Literal['provided','predicted']='provided'):
        if source_id not in sources or stage not in ('inlet','wash','soak','spin'):raise HTTPException(404,'Stage recording not found')
        lanes,available=stage_data(source_id,labels)
        if not available.get(stage) or segment<0 or segment>=len(lanes[stage]):raise HTTPException(404,'Stage interval not available')
        a,b,_=lanes[stage][segment];source=sources[source_id]
        if not source.is_file():raise HTTPException(404,'Original audio not found')
        stat=source.stat();key=hashlib.sha256(f'{source}|{stat.st_size}|{stat.st_mtime_ns}|{a}|{b}|flac-native-v1'.encode()).hexdigest()
        target=cache/(key+'.flac')
        with lock_guard:lock=locks.setdefault(key,threading.Lock())
        with lock:
            if not target.exists():
                temp=cache/(key+'.tmp')
                try:
                    with sf.SoundFile(source) as original:
                        start=max(0,round(a*original.samplerate));stop=min(original.frames,round(b*original.samplerate))
                        if stop<=start:raise HTTPException(404,'Empty stage interval')
                        original.seek(start)
                        subtype=original.subtype if original.subtype in ('PCM_16','PCM_24') else 'PCM_24'
                        with sf.SoundFile(temp,'w',samplerate=original.samplerate,channels=original.channels,format='FLAC',subtype=subtype) as clipped:
                            remaining=stop-start
                            while remaining:
                                block=original.read(min(remaining,original.samplerate*8),dtype='float32',always_2d=True)
                                if len(block)==0:raise RuntimeError('Unexpected end of source recording')
                                clipped.write(block);remaining-=len(block)
                    temp.replace(target)
                except Exception:
                    temp.unlink(missing_ok=True);raise
        return FileResponse(target,media_type='audio/flac',content_disposition_type='inline',
            headers={'X-Source-Start-Seconds':str(a),'X-Source-End-Seconds':str(b),'X-Label-Source':labels})

    @app.api_route('/'+FOLDER+'.zip',methods=['GET','HEAD'])
    def archive():return FileResponse(root/(FOLDER+'.zip'),media_type='application/zip',filename=FOLDER+'.zip')

    app.mount('/'+FOLDER,StaticFiles(directory=folder),name='waveforms')
    return app


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',default=os.environ.get('SMARTCARE_DATA_ROOT',str(Path.cwd())))
    p.add_argument('--port',type=int,default=8023);args=p.parse_args()
    uvicorn.run(create_app(args.data_root),host='127.0.0.1',port=args.port)
