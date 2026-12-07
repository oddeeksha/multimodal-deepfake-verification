import pandas as pd

def analyze_fakeavceleb(path: str):
    df = pd.read_csv(path)
    print("=" * 60)
    print("FAKEAVCELEB: LABEL, CATEGORY & METHOD COUNTS")
    print("=" * 60)

    # 1. Count per label, category, and method
    t_cat = (
        df.groupby(["label", "video_label", "audio_label", "category", "method"])
        .size()
        .reset_index(name="count")
    )
    t_cat["pct"] = (t_cat["count"] / len(df) * 100).round(2)
    t_cat.to_csv("results/eda/fav_counts_by_category_method.csv", index=False)
    print(t_cat.to_string(index=False))

    # 2. Per-signal balance (Video vs Audio)
    print("\n--- Per-Signal Label Balance (FakeAVCeleb) ---")
    sig_rows = []
    for sig in ["label", "video_label", "audio_label"]:
        vc = df[sig].value_counts().sort_index()
        n0, n1 = int(vc.get(0, 0)), int(vc.get(1, 0))
        sig_rows.append({
            "task": sig,
            "real_0": n0,
            "fake_1": n1,
            "ratio_real_to_fake": f"1 : {n1 / max(n0, 1):.2f}"
        })
    t_sig = pd.DataFrame(sig_rows)
    t_sig.to_csv("results/eda/fav_signal_balance.csv", index=False)
    print(t_sig.to_string(index=False))

    # 3. Identity counts (source_id)
    id_counts = df.groupby("source_id").size().reset_index(name="video_count").sort_values("video_count", ascending=False)
    id_counts.to_csv("results/eda/fav_identity_counts.csv", index=False)
    print(f"\n--- Identity Skew (source_id): {len(id_counts)} unique sources ---")
    print(f"Min: {id_counts['video_count'].min()} | Median: {id_counts['video_count'].median():.1f} | "
          f"Mean: {id_counts['video_count'].mean():.1f} | Max: {id_counts['video_count'].max()}")

    # 4. Race and gender counts (overall and per category)
    t_demo = df.groupby(["race", "gender", "category"]).size().unstack(fill_value=0).reset_index()
    t_demo["total"] = t_demo.iloc[:, 2:].sum(axis=1)
    t_demo.to_csv("results/eda/fav_race_gender_counts.csv", index=False)
    print("\n--- Race & Gender Distribution ---")
    print(t_demo.to_string(index=False))

def analyze_ffpp(path: str):
    df = pd.read_csv(path)
    print("\n" + "=" * 60)
    print("FACEFORENSICS++ C23: LABEL & METHOD COUNTS")
    print("=" * 60)

    # 1. Count per label, category, and method
    t_cat = (
        df.groupby(["label", "category", "method"])
        .size()
        .reset_index(name="count")
    )
    t_cat["pct"] = (t_cat["count"] / len(df) * 100).round(2)
    t_cat.to_csv("results/eda/ffpp_counts_by_method.csv", index=False)
    print(t_cat.to_string(index=False))

    # 2. Counts per identity (source_id) and source/target pair
    src_counts = df.groupby("source_id").size().reset_index(name="video_count").sort_values("video_count", ascending=False)
    src_counts.to_csv("results/eda/ffpp_source_id_counts.csv", index=False)

    fakes = df[df["label"] == 1]
    pair_counts = (
        fakes.groupby(["source_id", "target_id"])
        .size()
        .reset_index(name="method_count")
        .sort_values("method_count", ascending=False)
    )
    pair_counts.to_csv("results/eda/ffpp_source_target_pair_counts.csv", index=False)

    print(f"\n--- Identity & Pair Skew (FF++ c23) ---")
    print(f"Unique source_ids: {len(src_counts)} (min={src_counts['video_count'].min()}, "
          f"median={src_counts['video_count'].median():.1f}, max={src_counts['video_count'].max()})")
    print(f"Unique fake (source_id, target_id) pairs: {len(pair_counts)} "
          f"(min methods/pair={pair_counts['method_count'].min()}, max={pair_counts['method_count'].max()})")

if __name__ == "__main__":
    analyze_fakeavceleb("results/eda/manifest_fakeavceleb_clean.csv")
    analyze_ffpp("results/eda/manifest_ffpp_clean.csv")
    print("\nAll Step 3 tables saved to results/eda/")