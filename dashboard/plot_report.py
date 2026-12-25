from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    report_dir = REPO_ROOT / "data" / "reports"
    out_dir = REPO_ROOT / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(report_dir / "risk_summary.csv")
    pivot = summary_df.pivot(index="method", columns="confidence_level", values="var_amount")
    ax = pivot.plot(kind="bar", figsize=(8, 4.5), title="Portfolio VaR by Methodology ($)")
    ax.set_ylabel("VaR ($)")
    plt.tight_layout()
    plt.savefig(out_dir / "var_comparison.png", dpi=150)
    plt.close()

    bench_path = REPO_ROOT / "data" / "benchmark_results.csv"
    if bench_path.exists():
        bench_df = pd.read_csv(bench_path)
        sub = bench_df[bench_df["scenarios"] == 1000000]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for assets, grp in sub.groupby("assets"):
            ax.plot(grp["threads"], grp["speedup"], marker="o", label=f"{assets} assets")
        ax.set_title("OpenMP Monte Carlo Speedup (1,000,000 Scenarios)")
        ax.set_xlabel("Threads")
        ax.set_ylabel("Speedup (x)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "openmp_speedup.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()