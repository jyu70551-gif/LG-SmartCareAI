"""becken 정상/고장 세탁 회차 목록을 만들고 열 이름을 알기 쉽게 바꾼다.

출력: outputs/index/becken_cycles.csv (한 줄 = 세탁 한 회)
"""
import pandas as pd

from common import (AUDIO_CSV, AUDIO_ROOT, COURSE_KO, GENERAL_ROOT, INDEX_CSV,
                    MACHINES, RENAME, ROOT)


def main():
    d = pd.read_csv(AUDIO_CSV)
    d = d[d.machine.isin(MACHINES)].copy()

    d["상태"] = d.machine.map(MACHINES)
    d["label"] = (d["상태"] == "고장").astype(int)
    d["cycle_id"] = d.file_name.str.replace(".wav", "", regex=False)
    sub = d.file_path.str.split("/").str[-2]
    # 경로는 프로젝트 폴더 기준 상대경로로 저장 (다른 PC에서도 그대로 쓰도록). 읽을 때 common.abs_path
    d["audio_path"] = [(AUDIO_ROOT / p[2:].replace(".wav", ".flac")).relative_to(ROOT).as_posix()
                       for p in d.file_path]
    d["sensor_path"] = [(GENERAL_ROOT / m / s / f.replace(".wav", ".csv")).relative_to(ROOT).as_posix()
                        for m, s, f in zip(d.machine, sub, d.file_name)]
    d = d.rename(columns=RENAME)
    d["세탁코스_한글"] = d["세탁코스"].map(COURSE_KO)
    d["조건"] = d["세탁코스"] + "_" + d["온도"].astype(str)
    # 주 평가 세트: 정상/고장 모두 충분한 코스 + 실내 16℃ (실내온도 교란 제거)
    d["주평가"] = d["세탁코스"].isin(["cotton", "eco"]) & (d["실내온도"] == 16)

    cols = ["cycle_id", "상태", "label", "세탁코스", "세탁코스_한글", "온도", "세탁무게",
            "실제세탁무게", "실내온도", "조건", "주평가", "rpm", "cycle_duration",
            "timestamp", "audio_path", "sensor_path"]
    d = d[cols].sort_values(["상태", "timestamp"]).reset_index(drop=True)
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(INDEX_CSV, index=False, encoding="utf-8-sig")

    print(f"saved {INDEX_CSV}  ({len(d)} cycles)")
    print(pd.crosstab([d["세탁코스"], d["온도"]], [d["상태"], d["실내온도"]]))
    print("\n주평가 세트:", d[d["주평가"]].groupby("상태").size().to_dict())


if __name__ == "__main__":
    main()
