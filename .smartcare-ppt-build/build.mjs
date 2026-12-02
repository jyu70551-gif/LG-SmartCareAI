import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const root = process.cwd();
const build = path.join(root, ".smartcare-ppt-build");
const skill = "C:/Users/aicam/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations";
const python = "C:/Users/aicam/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe";
const font = "Malgun Gothic";
const deck = Presentation.create({slideSize:{width:1280,height:720}});

function text(slide, value, left, top, width, height, size, color, bold=false) {
  const box = slide.shapes.add({name:value.split("\n")[0], geometry:"textbox",
    position:{left,top,width,height},fill:"none",line:{fill:"none",width:0}});
  box.text = value;
  box.text.style = {typeface:font,fontSize:size,color,bold,insets:0,verticalAlignment:"top",autoFit:"none"};
}

async function photo(slide, file, alt, left, top, width, height) {
  slide.images.add({blob:await fs.readFile(path.join(root,"frontend","guides",file)),contentType:"image/png",
    alt,fit:"cover",position:{left,top,width,height}});
}

const navy="#12294F", blue="#235BDD", ink="#223958", muted="#496285", white="#FFFFFF", pale="#D6E6FF";

const first=deck.slides.add();
first.background.fill="#F4F8FF";
text(first,"SmartCare AI",70,65,555,78,64,navy,true);
text(first,"가전 자가조치와 A/S 상담",72,153,545,52,39,blue,true);
text(first,"신고한 증상을 바탕으로 모델별 자가조치를 안내합니다.\n문제가 계속되면 고객의 희망 방문 일정을 기록합니다.",73,230,555,90,22,ink);
await photo(first,"washer-error-display.png","세탁기 조작부에 OE가 표시된 생성 예시",660,65,550,336);
text(first,"세탁기 오류코드 표시창 예시 이미지",660,413,545,28,16,muted);
const stages = [
  ["01","기기 선택","등록 기기 및 모델 확인"],
  ["02","증상 확인","코드 선택 또는 증상 입력"],
  ["03","자가조치","매뉴얼에 따라 단계별 점검"],
  ["04","결과 기록","해결 확인 또는 A/S 신청"],
];
for (const [i,[n,title,body]] of stages.entries()) {
  const x=72+i*293;
  text(first,n,x,495,78,33,23,blue,true);
  text(first,title,x,536,268,42,27,navy,true);
  text(first,body,x,586,270,58,21,ink);
}
first.speakerNotes.text="고객용 웹 프로토타입. 코드가 확인되면 매뉴얼 점검을 먼저 안내하고, 코드가 없거나 확인이 어렵다면 상세 증상을 먼저 받는다. 미해결 시 사진·동영상·녹음과 희망 방문 일정을 기록한다. 화면 예시는 프로젝트 내 생성 이미지 frontend/guides/washer-error-display.png를 사용했다. 구현 근거: backend/agent.py, backend/web_app.py, docs/terminal-mvp.md.";

const second=deck.slides.add();
second.background.fill="#102956";
text(second,"매뉴얼 근거와 상담 리포트",70,57,1138,71,51,white,true);
text(second,"132개",70,152,515,92,72,"#91C0FF",true);
text(second,"매뉴얼이 연결된 세탁기 모델",73,250,495,45,28,white,true);
text(second,"PDF 48개와 한국어 웹 도움말 4개를 연결했습니다.\n조치 안내에 해당 문서의 페이지나 도움말 경로를 표시합니다.",73,305,575,72,20,pale);
await photo(second,"drain-hose-straight.png","배수 호스가 꺾이지 않게 놓인 생성 예시",73,395,520,220);
text(second,"배수 호스 자가조치 예시 이미지",73,627,520,27,16,pale);

text(second,"고객용 AI 리포트",655,162,540,44,29,white,true);
text(second,"고객이 입력한 증상과 오류코드로 가능한 원인을 정리합니다.\n조치 결과와 희망 방문 일정도 보여줍니다.",655,213,560,78,20,pale);
text(second,"기사용 상세 리포트 데이터",655,310,540,44,29,white,true);
text(second,"같은 상담 번호에 점검 근거, 첨부파일, 재발·상담 이력과\nA/S 신청 정보를 연결합니다.",655,360,555,73,21,pale);
text(second,"향후 연동",655,482,545,41,25,"#91C0FF",true);
text(second,"수음 장치·기기 자가진단 데이터 기반 선제 감지,\n기사 사이트 및 실제 배정 시스템 연동",655,531,545,80,21,pale);
second.speakerNotes.text="로컬 원본 매뉴얼 ZIP에서 모델과 문서가 확인된 자료를 연결한 수치다. 구조화된 상담 기록에서 고객용 요약을 보여주고, 기사용 상세 데이터는 내부 포맷으로 준비했다. 실제 기사 배정과 방문 예약 확정, 선제 감지 모델 및 기사 사이트는 향후 연동 범위다. 구현 근거: backend/manual_catalog.py, backend/manual_search.py, backend/reports.py 및 로컬 /api/models 확인 결과. 예시 이미지 출처: frontend/guides/drain-hose-straight.png (생성 이미지).";

const draft=path.join(build,"candidate.pptx");
const final=path.join(root,"output","SmartCare_AI_소개.pptx");
await (await PresentationFile.exportPptx(deck)).save(draft);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,"container_tools","artifact_tool_utils.mjs")).href);
await finalizePresentation({
  explicitTotalSlideCount:2, workspaceDir:root, candidatePath:draft, finalPath:final,
  pythonExecutable:python,
  integrityValidatorPath:path.join(skill,"container_tools","inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"container_tools","inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit"],
  fontPolicy:{basis:"design",families:[font]},verifyArtifactToolImport:true,
  receiptPath:path.join(build,"validation.json"),
});
const imported=await PresentationFile.importPptx(await (await import("@oai/artifact-tool")).FileBlob.load(final));
for (const [i,slide] of imported.slides.items.entries()) {
  const png=await imported.export({slide,format:"png",scale:1});
  await fs.writeFile(path.join(build,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
