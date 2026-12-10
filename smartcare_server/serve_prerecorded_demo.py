"""Local prerecorded-file demonstration; fresh full-file inference, no replay cache."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,asyncio,hashlib,io,json,math,threading,time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import uvicorn
from audio_model_utils import pcm
from representative_runtime import RepresentativeEvaluator

MAX_BYTES=24*1024*1024


def decode_input(payload):
    if not payload or len(payload)>MAX_BYTES:raise ValueError('음원은 24MB 이하로 선택해 주세요.')
    try:
        with sf.SoundFile(io.BytesIO(payload)) as f:
            if f.channels not in (1,2) or not 8000<=f.samplerate<=96000 or f.frames>f.samplerate*51:
                raise ValueError('50초 정도의 모노 또는 스테레오 음원을 선택해 주세요.')
            sr=f.samplerate;wave=f.read(dtype='float64',always_2d=True).mean(1)
    except (RuntimeError,sf.LibsndfileError) as e:
        raise ValueError('음원을 읽을 수 없습니다. WAV 또는 FLAC 파일을 사용해 주세요.') from e
    if not np.isfinite(wave).all():raise ValueError('음원에 올바르지 않은 수치가 있습니다.')
    duration=len(wave)/sr
    if not 49.95<=duration<=50.05:raise ValueError(f'현재 시연은 50초 파일용입니다. 선택한 파일: {duration:.2f}초')
    if sr!=16000:
        g=math.gcd(sr,16000);wave=resample_poly(wave,16000//g,sr//g)
    wave=np.pad(wave,(0,max(0,800000-len(wave))))[:800000]
    if np.abs(wave).max()>1.0001:raise ValueError('피크가 범위를 넘는 음원입니다. PCM WAV 파일을 사용해 주세요.')
    return pcm(wave),duration


def create_app(root=None):
    root=Path(root) if root is not None else None
    folder=root/'outputs/normal_cycle_waveforms_20261208/demo_audio_50s_20261209' if root else None
    manifest=json.loads((folder/'results.json').read_text(encoding='utf8')) if folder and (folder/'results.json').is_file() else {'rows':[]}
    examples={r['id']:r for r in manifest['rows']}
    example_paths={k:folder/v['demo_url'] for k,v in examples.items()}
    six_folder=root/'outputs/normal_cycle_waveforms_20261208/demo_six_kinds_20261210' if root else None
    six_ready=bool(six_folder and (six_folder/'results.json').is_file())
    if six_ready:
        for row in json.loads((six_folder/'results.json').read_text(encoding='utf8'))['rows']:
            examples[row['id']]=dict(row,url='/six-kinds-audio/'+row['demo_url'])
            example_paths[row['id']]=six_folder/row['demo_url']
    final_folder=root/'outputs/normal_cycle_waveforms_20261208/demo_five_kinds_plus24_20261210' if root else None
    final_ready=bool(final_folder and (final_folder/'results.json').is_file())
    if final_ready:
        examples={}
        example_paths={}
        for row in json.loads((final_folder/'results.json').read_text(encoding='utf8'))['rows']:
            examples[row['id']]=dict(row,url='/final-demo-audio/'+row['demo_url'])
            example_paths[row['id']]=final_folder/row['demo_url']
    review_folder=root/'outputs/normal_cycle_waveforms_20261208/metal_cofire_listening_20261209' if root else None
    if not final_ready and review_folder and (review_folder/'manifest.json').is_file():
        reviews=json.loads((review_folder/'manifest.json').read_text(encoding='utf8'))['rows']
        for row in reviews:
            identity='review_'+str(row['number'])
            examples[identity]=dict(id=identity,title=f"검토 {row['number']}번 · {row['title']} · {row['level_db']}dB",variant='review',
                                    url='/review-audio/'+row['clip_url'])
            example_paths[identity]=review_folder/row['clip_url']
    decision_mode='representative'
    torch.set_num_threads(2)
    evaluator=RepresentativeEvaluator()
    model_name='representative_joint_v1'
    lock=threading.Lock()
    # Warm the already loaded model; no result from this warmup is ever returned.
    evaluator.evaluate(np.zeros(800000,dtype=np.int16),'startup_warmup')
    app=FastAPI()

    def run(payload):
        if not lock.acquire(blocking=False):raise HTTPException(429,'다른 파일을 분석 중입니다. 잠시 후 다시 시도해 주세요.')
        try:
            started=time.perf_counter()
            try:wave,duration=decode_input(payload)
            except ValueError as error:raise HTTPException(422,str(error)) from error
            decoded=time.perf_counter();digest=hashlib.sha256(payload).hexdigest()
            ev=evaluator.evaluate(wave,'upload_'+digest[:16]);inferred=time.perf_counter()
            decisions=ev['decisions']
            evaluator.verify_unchanged()
            return dict(input_duration_s=duration,analysis_mode='prerecorded_full_file',source_sha256=digest,
                        measured_inference_s=inferred-decoded,measured_processing_s=time.perf_counter()-started,
                        model=model_name,rule=ev['rule'],decisions=decisions,
                        decision_mode=decision_mode,window_representatives=ev.get('window_representatives'),
                        context_usage=ev['context_usage'],
                        events=ev['events'],stages=ev['stages'],weights_sha256=evaluator.hashes['head'],
                        result_is_fresh_inference=True,real_time_microphone_mode=False)
        finally:lock.release()

    async def analyze(payload):
        try:return await asyncio.wait_for(run_in_threadpool(run,payload),timeout=30)
        except asyncio.TimeoutError as error:raise HTTPException(504,'분석 시간이 초과됐습니다. 잠시 후 다시 시도해 주세요.') from error

    @app.get('/')
    def index():return FileResponse(Path(__file__).parent/'waveform_viewer/prerecorded_demo.html',media_type='text/html')

    @app.get('/api/examples')
    def list_examples():
        return dict(model=model_name,decision_mode=decision_mode,ready=True,examples_available=bool(examples),report_url='/final-demo-audio/index.html' if final_ready else '/six-kinds-audio/index.html' if six_ready else '/audio/index.html',package_url='/final-demo-audio/demo_five_kinds_plus24.zip' if final_ready else '/six-kinds-audio/demo_six_kinds.zip' if six_ready else '/audio/demo_audio_pack.zip',examples=[dict(id=r['id'],title=r['title'],variant=r['variant'],
                    url=r.get('url','/audio/'+r.get('demo_url','')),duration_s=50,provenance_note=r.get('provenance_note',''),synthetic_fault_source=r.get('synthetic_fault_source',False)) for r in examples.values()])

    @app.post('/api/analyze-example')
    async def analyze_example(request:Request):
        try:body=await request.json()
        except (ValueError,UnicodeDecodeError) as e:raise HTTPException(400,'올바른 요청이 아닙니다.') from e
        identity=body.get('id') if isinstance(body,dict) else None
        if not isinstance(identity,str) or identity not in examples:raise HTTPException(404,'선택한 시연 파일이 없습니다.')
        return await analyze(example_paths[identity].read_bytes())

    @app.post('/api/analyze')
    async def analyze_upload(request:Request):
        data=bytearray()
        async for chunk in request.stream():
            if len(data)+len(chunk)>MAX_BYTES:raise HTTPException(413,'파일 크기는 24MB 이하여야 합니다.')
            data.extend(chunk)
        return await analyze(bytes(data))

    if folder and folder.is_dir():app.mount('/audio',StaticFiles(directory=folder),name='demo-audio')
    if review_folder and review_folder.is_dir():app.mount('/review-audio',StaticFiles(directory=review_folder),name='review-audio')
    if six_ready:app.mount('/six-kinds-audio',StaticFiles(directory=six_folder),name='six-kinds-audio')
    if final_ready:app.mount('/final-demo-audio',StaticFiles(directory=final_folder),name='final-demo-audio')
    return app


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',help='Optional local demo-audio data root; model weights are bundled');ap.add_argument('--port',type=int,default=8034);args=ap.parse_args()
    uvicorn.run(create_app(args.data_root),host='127.0.0.1',port=args.port)
