"""
시니어 달리기 참여 추이 분석 (2016~2025)

입력: G3_2016-2025_통합분석데이터.csv
실행: python senior_running_analysis.py
필요 패키지: pip install pandas numpy matplotlib

분석 기준
- 대상: 생활체육 참여자(H_참여자=1), 50~69세, 2016~2025년
- 50~59세 / 60~69세 비교
- 걷기: 종목 통합코드 402
- 달리기: 종목 통합코드 401(조깅·마라톤), 403(육상)
- 비중 분모: 해당 연도·연령그룹의 생활체육 참여자 전체
- 가중치: H_WT_정규화

주의
- H_종목1_통합코드 기준의 주 종목 분석이며 복수 종목 전체 참여율이 아님.
- 걷기/달리기는 운동 강도의 대리 분류일 뿐 실제 개인 운동 강도를 확정하지 않음.
- 연도별 반복 횡단면 비교이며 동일인을 추적한 패널 분석이 아님.
- 신뢰구간은 Kish 유효표본크기 기반의 단순 근사치로, 복합표본설계 분산 추정치가 아님.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "G3_2016-2025_통합분석데이터.csv"
OUTPUT_DIR = BASE_DIR / "analysis_output"

def read_input(path):
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            pass
    raise ValueError("CSV 인코딩을 읽지 못했습니다. 파일 인코딩을 확인하세요.")

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"입력 파일이 없습니다: {INPUT_FILE}\n"
            "통합 CSV를 이 .py 파일과 같은 폴더에 넣거나 INPUT_FILE 경로를 수정하세요."
        )

    OUTPUT_DIR.mkdir(exist_ok=True)
    df = read_input(INPUT_FILE)

    required = [
        "H_연도", "H_연령", "H_참여자",
        "H_종목1_통합코드", "H_WT_정규화"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"필수 열이 없습니다: {missing}")

    for src, dst in [
        ("H_연도", "연도"),
        ("H_연령", "연령"),
        ("H_참여자", "참여자"),
        ("H_종목1_통합코드", "종목코드"),
        ("H_WT_정규화", "가중치"),
    ]:
        df[dst] = pd.to_numeric(df[src], errors="coerce")

    base = df[
        df["연도"].between(2016, 2025)
        & df["연령"].between(50, 69)
        & (df["참여자"] == 1)
    ].copy()
    base = base.dropna(subset=["가중치"])
    base = base[base["가중치"] >= 0].copy()

    if base.empty:
        raise ValueError("분석 대상 데이터가 없습니다.")

    base["연령그룹"] = np.where(
        base["연령"].between(50, 59), "50~59세", "60~69세"
    )
    base["운동유형"] = np.select(
        [
            base["종목코드"].isin([402]),
            base["종목코드"].isin([401, 403]),
        ],
        ["걷기", "달리기"],
        default="기타",
    )

    rows = []
    for (year, age), group in base.groupby(["연도", "연령그룹"]):
        w = group["가중치"].astype(float)
        total_w = w.sum()
        if total_w <= 0:
            continue

        sum_w2 = np.square(w).sum()
        kish_n = total_w**2 / sum_w2 if sum_w2 > 0 else np.nan

        for sport in ["걷기", "달리기"]:
            mask = group["운동유형"].eq(sport)
            rate = w.loc[mask].sum() / total_w * 100
            p = rate / 100

            if pd.notna(kish_n) and kish_n > 0:
                se = np.sqrt(max(p * (1 - p), 0) / kish_n)
                ci_low = max(0, (p - 1.96 * se) * 100)
                ci_high = min(100, (p + 1.96 * se) * 100)
            else:
                ci_low, ci_high = np.nan, np.nan

            rows.append({
                "연도": int(year),
                "연령그룹": age,
                "운동유형": sport,
                "참여비중(%)": rate,
                "운동유형_원표본수": int(mask.sum()),
                "전체_원표본수": len(group),
                "유효표본크기_Kish": kish_n,
                "95%CI_하한_근사(%)": ci_low,
                "95%CI_상한_근사(%)": ci_high,
            })

    result = pd.DataFrame(rows).sort_values(
        ["연령그룹", "운동유형", "연도"]
    )
    if result.empty:
        raise ValueError("연도별 집계 결과가 없습니다.")

    result.to_csv(
        OUTPUT_DIR / "연도별_걷기_달리기_참여비중.csv",
        index=False, encoding="utf-8-sig"
    )

    running = result[result["운동유형"] == "달리기"].copy()
    start_end = running[running["연도"].isin([2016, 2025])].pivot(
        index="연령그룹", columns="연도", values="참여비중(%)"
    )
    if 2016 not in start_end.columns or 2025 not in start_end.columns:
        raise ValueError("2016년 또는 2025년 달리기 데이터가 없어 비교할 수 없습니다.")

    start_end["증가폭(%p)"] = start_end[2025] - start_end[2016]
    start_end["상대증가율(%)"] = np.where(
        start_end[2016] != 0,
        (start_end[2025] / start_end[2016] - 1) * 100,
        np.nan,
    )
    change = start_end.reset_index()
    change.to_csv(
        OUTPUT_DIR / "연령대별_달리기_2016대비2025변화.csv",
        index=False, encoding="utf-8-sig"
    )

    plt.rcParams["font.family"] = (
        "Malgun Gothic" if sys.platform.startswith("win") else "DejaVu Sans"
    )
    plt.rcParams["axes.unicode_minus"] = False

    # 그래프 1: 각 연령대 걷기·달리기 추이
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, age in zip(axes, ["50~59세", "60~69세"]):
        part = result[result["연령그룹"] == age]
        for sport in ["걷기", "달리기"]:
            s = part[part["운동유형"] == sport].sort_values("연도")
            ax.plot(s["연도"], s["참여비중(%)"], marker="o",
                    linewidth=2, label=sport)
        ax.set_title(f"{age} 걷기·달리기 참여 비중")
        ax.set_xlabel("연도")
        ax.set_ylabel("참여 비중 (%)")
        ax.set_xticks(range(2016, 2026))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("연령대별 걷기·달리기 참여 비중 변화 (2016~2025)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "그래프1_연령대별_걷기_달리기_추이.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 그래프 2: 50대·60대 달리기 비교와 근사 신뢰구간
    fig, ax = plt.subplots(figsize=(11, 6))
    for age in ["50~59세", "60~69세"]:
        s = running[running["연령그룹"] == age].sort_values("연도")
        ax.plot(s["연도"], s["참여비중(%)"], marker="o",
                linewidth=2, label=age)
        ax.fill_between(s["연도"], s["95%CI_하한_근사(%)"],
                        s["95%CI_상한_근사(%)"], alpha=0.12)
    ax.set_title("50대와 60대 달리기 참여 비중 비교 (2016~2025)")
    ax.set_xlabel("연도")
    ax.set_ylabel("달리기 참여 비중 (%)")
    ax.set_xticks(range(2016, 2026))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "그래프2_50대_vs_60대_달리기.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 그래프 3: 2016년 대비 2025년 변화량
    fig, ax = plt.subplots(figsize=(8, 5))
    change.set_index("연령그룹")["증가폭(%p)"].plot(kind="bar", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("연령대별 달리기 참여 비중 변화 (2016년 대비 2025년)")
    ax.set_xlabel("연령 그룹")
    ax.set_ylabel("변화량 (%p)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "그래프3_달리기_증가폭_비교.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n[달리기 참여 비중: 2016년 대비 2025년]")
    print(change.round(3).to_string(index=False))

    print("\n[2024~2025년 달리기 원표본 수]")
    print(
        running[running["연도"].isin([2024, 2025])][
            ["연도", "연령그룹", "참여비중(%)",
             "운동유형_원표본수", "전체_원표본수"]
        ].round(3).to_string(index=False)
    )

    print(f"\n분석 결과 저장 위치: {OUTPUT_DIR.resolve()}")
    print("CSV 2개와 PNG 그래프 3개가 생성되었습니다.")

if __name__ == "__main__":
    main()
