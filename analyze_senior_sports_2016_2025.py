"""
60세 이상 생활체육 운동 종목 변화 분석 (2016~2025)

입력 파일:
  data/G3_2016-2025_통합분석데이터.csv

필요 패키지:
  pip install pandas numpy matplotlib

분석 정의:
- 60세 이상(H_연령 >= 60)
- 생활체육 참여자(H_참여자 == 1)
- 대표/주요 종목(H_종목1_명)
- 가중치: H_WT_정규화 우선, 없으면 H_WT

주의:
H_종목1_명은 대표/주요 운동 종목 변수입니다.
결과는 전체 복수응답 운동 종목별 참여율이 아니라
'참여자 중 대표 종목 구성비'입니다.
연도별 독립 횡단면 조사이므로 동일 개인의 종단 변화로 해석하지 않습니다.
"""

from pathlib import Path
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_FILE = DATA_DIR / "G3_2016-2025_통합분석데이터.csv"

# 환경변수로 다른 경로를 지정할 수도 있음
if os.getenv("SENIOR_SPORTS_CSV"):
    DATA_FILE = Path(os.environ["SENIOR_SPORTS_CSV"]).expanduser()

# 2. 한글 폰트
if sys.platform.startswith("win"):
    plt.rcParams["font.family"] = "Malgun Gothic"
elif sys.platform == "darwin":
    plt.rcParams["font.family"] = "AppleGothic"
else:
    plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_data(path):
    if not path.exists():
        raise FileNotFoundError(
            f"\n통합 CSV 파일을 찾을 수 없습니다: {path}\n"
            "프로젝트 폴더 안에 data 폴더를 만들고 "
            "'G3_2016-2025_통합분석데이터.csv' 파일을 넣어 주세요."
        )
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp949", low_memory=False)
    print(f"[완료] 데이터 불러오기: {path}")
    print(f"[확인] 데이터 크기: {df.shape[0]:,}행 × {df.shape[1]:,}열")
    return df


def prepare_data(df):
    required = ["H_연도", "H_연령", "H_참여자", "H_종목1_명"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"필수 컬럼이 없습니다: {missing}. 실제 컬럼명을 확인하세요.")

    if "H_WT_정규화" in df.columns:
        weight_col = "H_WT_정규화"
    elif "H_WT" in df.columns:
        weight_col = "H_WT"
    else:
        raise KeyError("가중치 컬럼 H_WT_정규화 또는 H_WT를 찾을 수 없습니다.")

    for col in ["H_연도", "H_연령", "H_참여자", weight_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["H_종목1_명"] = df["H_종목1_명"].astype("string").str.strip()

    senior = df[
        df["H_연도"].between(2016, 2025)
        & (df["H_연령"] >= 60)
        & (df["H_참여자"] == 1)
    ].copy()

    senior = senior.dropna(subset=["H_연도", "H_종목1_명", weight_col])
    senior = senior[
        senior["H_종목1_명"].ne("")
        & senior["H_종목1_명"].ne("nan")
        & (senior[weight_col] > 0)
    ]
    if senior.empty:
        raise ValueError("분석 대상이 없습니다. 연령·참여자 변수 코딩을 확인하세요.")

    senior["H_연도"] = senior["H_연도"].astype(int)
    print(f"[확인] 적용 가중치: {weight_col}")
    print(f"[완료] 60세 이상 참여자 유효 응답: {len(senior):,}건")
    print("연도별 응답 건수:")
    print(senior.groupby("H_연도").size().to_string())
    return senior, weight_col


def calculate_results(senior, weight_col):
    # 연도별·대표종목별 가중 응답 합계
    summary = (
        senior.groupby(["H_연도", "H_종목1_명"], observed=True)[weight_col]
        .sum().rename("가중응답").reset_index()
    )
    summary["연도별_가중합"] = summary.groupby("H_연도")["가중응답"].transform("sum")
    summary["참여비중(%)"] = summary["가중응답"] / summary["연도별_가중합"] * 100
    sport_share = summary[
        ["H_연도", "H_종목1_명", "가중응답", "참여비중(%)"]
    ].rename(columns={"H_연도": "연도", "H_종목1_명": "대표운동종목"})

    pivot = sport_share.pivot(
        index="대표운동종목", columns="연도", values="참여비중(%)"
    )
    if 2016 not in pivot.columns or 2025 not in pivot.columns:
        raise ValueError(
            "2016년 또는 2025년 자료가 없습니다. "
            f"현재 연도: {sorted(sport_share['연도'].unique())}"
        )

    change = pivot[[2016, 2025]].copy().rename(
        columns={2016: "2016년(%)", 2025: "2025년(%)"}
    )
    change["증감폭(%p)"] = change["2025년(%)"] - change["2016년(%)"]
    change = change.reset_index().sort_values("증감폭(%p)", ascending=False)
    return sport_share, pivot, change


def make_charts(sport_share, pivot, change):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 그래프 1: 2016년 대비 2025년 증감
    plot_df = change.dropna(subset=["증감폭(%p)"]).sort_values("증감폭(%p)")
    fig, ax = plt.subplots(figsize=(11, max(6, len(plot_df) * 0.34)))
    ax.barh(plot_df["대표운동종목"], plot_df["증감폭(%p)"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("60세 이상 대표 운동 종목 구성비 변화 (2016년 대비 2025년)")
    ax.set_xlabel("증감 폭 (%p)")
    ax.set_ylabel("대표 운동 종목")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "그래프1_대표종목_2016대비2025변화.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 그래프 2: 걷기 추이
    walking = sport_share[sport_share["대표운동종목"].astype(str).str.strip() == "걷기"]
    if not walking.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(walking["연도"], walking["참여비중(%)"], marker="o", linewidth=2)
        ax.set_title("60세 이상 대표 운동 종목 중 걷기 비중 추이")
        ax.set_xlabel("조사 연도")
        ax.set_ylabel("대표 종목 구성비 (%)")
        ax.set_xticks(range(2016, 2026))
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "그래프2_걷기_연도별추이.png",
                    dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        warnings.warn("'걷기' 종목을 찾지 못해 걷기 그래프를 생략했습니다.")

    # 그래프 3: 평균 구성비 상위 10개 종목 추세
    top = sport_share.groupby("대표운동종목")["참여비중(%)"].mean().nlargest(10).index
    trend = sport_share[sport_share["대표운동종목"].isin(top)].pivot(
        index="연도", columns="대표운동종목", values="참여비중(%)"
    ).sort_index()

    fig, ax = plt.subplots(figsize=(13, 6))
    for sport in trend.columns:
        ax.plot(trend.index, trend[sport], marker="o", linewidth=1.7, label=sport)
    ax.set_title("60세 이상 대표 운동 종목 상위 10개 연도별 추세")
    ax.set_xlabel("조사 연도")
    ax.set_ylabel("대표 종목 구성비 (%)")
    ax.set_xticks(range(2016, 2026))
    ax.grid(alpha=0.3)
    ax.legend(title="운동 종목", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "그래프3_상위10개종목_연도별추세.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 60)
    print("60세 이상 생활체육 운동 종목 변화 분석 (2016~2025)")
    print("=" * 60)

    df = load_data(DATA_FILE)
    senior, weight_col = prepare_data(df)
    sport_share, pivot, change = calculate_results(senior, weight_col)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sport_share.to_csv(
        OUTPUT_DIR / "결과1_연도별_대표운동종목_가중비중.csv",
        index=False, encoding="utf-8-sig"
    )
    change.to_csv(
        OUTPUT_DIR / "결과2_2016대비2025_종목별증감.csv",
        index=False, encoding="utf-8-sig"
    )
    make_charts(sport_share, pivot, change)

    print("\n[결과] 2016년 대비 2025년 종목별 증감 TOP 10")
    print(change.head(10).round(2).to_string(index=False))
    print(f"\n[완료] 결과 파일 저장 위치: {OUTPUT_DIR.resolve()}")
    print("\n해석 주의: H_종목1_명 기준 대표 종목 구성비이며, "
          "전체 복수응답 종목별 참여율이 아닙니다.")


if __name__ == "__main__":
    main()
