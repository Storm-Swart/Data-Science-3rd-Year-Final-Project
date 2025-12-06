import os
import re
import warnings
from textwrap import shorten
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, balanced_accuracy_score
)
from sklearn.exceptions import ConvergenceWarning
from matplotlib.patches import FancyBboxPatch, ConnectionPatch


excel_path = "/Users/sasha/Desktop/Exploring the Impact of MyLMS on Student Success at Eduvos  (Responses).xlsx"
out_dir = "/Users/sasha/Desktop/outputs"
os.makedirs(out_dir, exist_ok=True)


KEEP_OPEN_TEXT_IN_FULL_EXPORT = True
KEEP_TIMESTAMPS_IN_FULL_EXPORT = False


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


YES_SET = {"yes", "y", "true", "1"}
NO_SET  = {"no", "n", "false", "0"}
NOT_REALLY_SET = {
    "maybe", "sometimes", "occasionally", "unsure", "not sure", "neutral",
    "rarely", "not really", "na", "n/a", "-", "prefer not to say",
    "prefer not", "idk"
}

def clean_str(x):
    if pd.isna(x): return x
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("–", "-").replace("—", "-")
    return s

def normalise_yes_no_ternary(series: pd.Series) -> pd.Series:
    """Map to {Yes, No, Not really} for yes/no(-ish) questions."""
    def map_val(v):
        if pd.isna(v): return np.nan
        lv = clean_str(v).lower()
        if lv in YES_SET or lv == "yes": return "Yes"
        if lv in NO_SET  or lv == "no":  return "No"
        if lv in NOT_REALLY_SET:         return "Not really"
        if lv in {"t","true","yep","yeah"}: return "Yes"
        if lv in {"f","false","nope"}:      return "No"
        return "Not really" 
    return series.apply(map_val)


HOUR_PAT = re.compile(r"(?i)(\d+(\.\d+)?)\s*(h|hr|hrs|hour|hours)")
MIN_PAT  = re.compile(r"(?i)(\d+(\.\d+)?)\s*(m|min|mins|minute|minutes)")

def to_minutes(cell):
    if pd.isna(cell): return np.nan
    s = clean_str(cell).lower()
    
    r = re.findall(r"(\d+(\.\d+)?)\s*-\s*(\d+(\.\d+)?)", s)
    if r:
        a = float(r[0][0]); b = float(r[0][2])
        if "min" in s:  return (a + b) / 2.0
        if "hour" in s or "hr" in s or re.search(r"\bh\b", s):
            return (a + b) / 2.0 * 60.0
    m = MIN_PAT.search(s)
    h = HOUR_PAT.search(s)
    if m and not h: return float(m.group(1))
    if h and not m: return float(h.group(1)) * 60.0
    
    try: return float(s)
    except: return np.nan

def bin_minutes(val):
    if pd.isna(val): return np.nan
    v = float(val)
    if v < 15:   return "<15 min"
    if v < 30:   return "15–29 min"
    if v < 60:   return "30–59 min"
    if v < 120:  return "60–119 min"
    if v < 240:  return "120–239 min"
    return "240+ min"

def is_time_col(colname: str) -> bool:
    c = colname.lower()
    return any(k in c for k in ["duration", "time", "hour", "minute", "per login", "per week"])

def convert_likert_1_5(series: pd.Series) -> pd.Series:
    """Coerce to integer scale 1..5 (no decimals) when appropriate."""
    s = series.apply(lambda x: clean_str(x) if not pd.isna(x) else x)
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().mean() > 0.5 and s.dropna().between(1, 5).mean() > 0.9:
        return s.round().astype("Int64")
    return series

def save_fig(fig, path, dpi=200):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if not os.path.exists(excel_path):
    raise FileNotFoundError(f"Excel not found: {excel_path}")
df_raw = pd.read_excel(excel_path)
df_raw.columns = [str(c).strip() for c in df_raw.columns]


target_col = None

for c in df_raw.columns:
    lc = c.lower()
    if ("average grade" in lc or "grade range" in lc or "academic performance" in lc) and "current" in lc:
        target_col = c; break
if target_col is None:
    for c in df_raw.columns:
        if "grade" in c.lower() or "outcome" in c.lower() or "status" in c.lower():
            target_col = c; break

if target_col is None:
    cand = [(c, df_raw[c].nunique(dropna=True)) for c in df_raw.columns]
    cand = [(c, k) for c, k in cand if 2 <= k <= 6]
    cand.sort(key=lambda x: x[1])
    if cand:
        target_col = cand[0][0]
        print(f"[AUTO] Using target column: {target_col}")
    else:
        raise ValueError("Could not detect a target column. Set `target_col` manually.")


df = df_raw.copy()
for col in df.columns:
    df[col] = df[col].apply(clean_str)

timestamp_cols = [c for c in df.columns if "timestamp" in c.lower()]
open_text_like = [
    "features do you find most useful",
    "challenges do you face",
    "what engagement behaviour",
    "additional features would you like",
    "any further comments"
]
drop_cols = set(timestamp_cols)
for c in df.columns:
    lc = c.lower()
    if any(k in lc for k in open_text_like):
        drop_cols.add(c)

feature_cols = [c for c in df.columns if c not in drop_cols and c != target_col]


for col in feature_cols:
    df[col] = normalise_yes_no_ternary(df[col])
    if is_time_col(col):
        mins = df[col].apply(to_minutes)
        df[col] = mins.apply(bin_minutes)


for col in feature_cols:
    df[col] = convert_likert_1_5(df[col])


df = df.dropna(subset=[target_col]).copy()


valid_feature_cols = []
for c in feature_cols:
    s = df[c]
    if s.dropna().nunique() >= 2:
        valid_feature_cols.append(c)
feature_cols = valid_feature_cols


numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
categorical_cols = [c for c in feature_cols if c not in numeric_cols]


def rebin_grade(v: str) -> str:
    s = str(v).strip().replace(" ", "").replace("–", "-")
    if s.lower().startswith("below"): return "<60%"
    if s in {"50-59%","50–59%"}: return "<60%"
    if s in {"60-69%"}: return "60–69%"
    if s in {"70-79%"}: return "70–79%"
    if s in {"80%+","80+%"}: return "80%+"
    return v

y_binned = df[target_col].astype(str).apply(rebin_grade)
vc = y_binned.value_counts()
valid_classes = vc[vc >= 2].index.tolist()
mask_keep = y_binned.isin(valid_classes)

X = df.loc[mask_keep, feature_cols].copy()
y = y_binned.loc[mask_keep].copy()


open_text_cols = []
for c in df.columns:
    lc = c.lower()
    if any(k in lc for k in open_text_like):
        open_text_cols.append(c)

constant_or_allmissing = []
for c in df.columns:
    if c == target_col:
        continue
    nun = df[c].dropna().nunique()
    if nun < 2:
        constant_or_allmissing.append(c)

kept_for_modelling = set(feature_cols)

audit_rows = []
for c in df.columns:
    reason = []
    if c in timestamp_cols: reason.append("timestamp")
    if c in open_text_cols: reason.append("open_text")
    if c in constant_or_allmissing: reason.append("constant_or_allmissing")
    if c in kept_for_modelling:
        status = "kept_for_modelling"
    elif c == target_col:
        status = "target"
    else:
        status = "excluded_from_modelling"
    audit_rows.append({
        "column": c,
        "status": status,
        "reason": ",".join(reason) if reason else ("-" if status in {"kept_for_modelling","target"} else "other"),
        "n_unique_non_na": int(df[c].dropna().nunique()),
        "dtype": str(df[c].dtype)
    })
audit_df = pd.DataFrame(audit_rows).sort_values(["status","column"])

full_export_cols = []
for c in df.columns:
    if c in timestamp_cols and not KEEP_TIMESTAMPS_IN_FULL_EXPORT:
        continue
    if c in open_text_cols and not KEEP_OPEN_TEXT_IN_FULL_EXPORT:
        continue
    full_export_cols.append(c)
if target_col not in full_export_cols:
    full_export_cols.append(target_col)

try:
    engine = "openpyxl"
except Exception:
    engine = None

clean_full = df.copy()
clean_full["target_binned"] = y_binned
full_xlsx = os.path.join(out_dir, "clean_dataset_full.xlsx")
with pd.ExcelWriter(full_xlsx, engine=engine) as writer:
    clean_full.loc[:, full_export_cols + ["target_binned"]].to_excel(
        writer, index=False, sheet_name="FULL_CLEANED"
    )
    audit_df.to_excel(writer, index=False, sheet_name="AUDIT")
    y_binned.value_counts().rename_axis("target_binned").to_frame("count").to_excel(
        writer, sheet_name="TARGET_COUNTS"
    )

clean_model = X.copy()
clean_model["target_binned"] = y.values
clean_model["target_original"] = df.loc[mask_keep, target_col].values
ordered_cols = [c for c in clean_model.columns if c not in ("target_binned", "target_original")] + ["target_binned", "target_original"]
clean_model = clean_model.loc[:, ordered_cols]

model_xlsx = os.path.join(out_dir, "clean_dataset_model_ready.xlsx")
with pd.ExcelWriter(model_xlsx, engine=engine) as writer:
    clean_model.to_excel(writer, index=False, sheet_name="MODEL_READY")
    audit_df.to_excel(writer, index=False, sheet_name="AUDIT")


numeric_transform = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transform = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocess = ColumnTransformer(transformers=[
    ("num", numeric_transform, numeric_cols),
    ("cat", categorical_transform, categorical_cols)
])

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=None
    )

sample_xlsx = os.path.join(out_dir, "clean_sample.xlsx")
pd.concat([X_train, y_train.rename("target_binned")], axis=1).head(50)\
  .to_excel(sample_xlsx, index=False, engine=engine)


pipe_logreg = Pipeline(steps=[
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=500))
])
pipe_rf = Pipeline(steps=[
    ("prep", preprocess),
    ("model", RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1))
])

pipe_logreg.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)


def _wrap(text, chars=36):
    parts = []
    for para in str(text).split("\n"):
        parts.extend(textwrap.wrap(para, width=chars) or [""])
    return parts

def _box(ax, x, y, text, w=3.8, fc="#f6f9ff", ec="#6b8afd", lw=1.5, fontsize=10, wrap_chars=38):
    lines = _wrap(text, chars=wrap_chars)
    h_per_line = 0.32
    h = max(0.9, h_per_line * len(lines) + 0.28)
    patch = FancyBboxPatch((x, y - h), w, h,
                           boxstyle="round,pad=0.25,rounding_size=0.05",
                           linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w/2, y - h/2.0, "\n".join(lines), ha="center", va="center", fontsize=fontsize)
    return (x, y - h, w, h)

def _arrow(ax, p_from_xy, p_to_xy, color="#555", lw=1.3):
    con = ConnectionPatch(p_from_xy, p_to_xy, "data", "data",
                          arrowstyle="-|>", shrinkA=8, shrinkB=8,
                          mutation_scale=12, linewidth=lw, color=color)
    ax.add_artist(con)

def _short_list(names, n=6):
    names = [str(nm) for nm in names]
    if not names:
        return "-"
    if len(names) <= n:
        return ", ".join(names)
    return ", ".join(names[:n]) + ", …"

def draw_pipeline_flow_png(pipe, title, save_path, numeric_cols, categorical_cols):
    """
    Auto-scaling, legible flow chart for the sklearn pipeline.
    Exports PNG + SVG (SVG scales infinitely without blur).
    """
    prep = pipe.named_steps["prep"]
    ohe = prep.named_transformers_["cat"].named_steps["onehot"]
    cats = ohe.categories_ if hasattr(ohe, "categories_") else []
    ohe_dim = sum(len(c) for c in cats)

    num_count = len(numeric_cols)
    cat_count = len(categorical_cols)

   
    ex_num = _short_list(numeric_cols, 8)
    ex_cat = _short_list(categorical_cols, 8)
    max_label_len = max(len(ex_num), len(ex_cat), 20)
    many_cats = max((len(c) for c in cats), default=0)

    
    W = 3.8 + 0.02 * max(0, max_label_len - 30) + 0.01 * max(0, many_cats - 12)
    W = min(max(W, 3.8), 7.5)  
    wrap_chars = int(10 * W)   

    
    X_L = 0.8
    X_R = X_L + W + 2.0 + W  
    X_C = (X_L + X_R) / 2.0 - W/2.0  

    GAP_V = 0.55  

    def block_h(text):
        n_lines = max(1, len(_wrap(text, chars=wrap_chars)))
        return max(0.9, 0.32 * n_lines + 0.28)

    num_title = f"NUMERIC PATH\n{num_count} col(s)\nExamples: {ex_num}"
    cat_title = f"CATEGORICAL PATH\n{cat_count} col(s)\nExamples: {ex_cat}"
    h_num = sum([block_h("Impute (median)"), block_h(num_title), block_h("StandardScaler")]) + 2 * GAP_V
    h_cat = sum([block_h("Impute (mode)"), block_h(cat_title), block_h(f"OneHotEncoder\n→ {ohe_dim} features")]) + 2 * GAP_V

    branches_h = max(h_num, h_cat)

    title_margin = 1.0
    ct_block_h  = block_h("ColumnTransformer\n(split by type)")
    concat_h    = block_h("Concatenate\n(Numeric + One-hot)")
    model_h     = block_h("Model")
    mid_gap     = 1.0
    bottom_gap  = 1.2
    top_margin  = 1.4

    H_units = (title_margin + ct_block_h + mid_gap +
               branches_h + mid_gap + concat_h + mid_gap + model_h + bottom_gap)

    
    fig_w_inches = max(14, 0.8 * (X_R - X_L + W + 2.5))
    fig_h_inches = max(10, 0.95 * H_units)
    dpi = 300

    fig, ax = plt.subplots(figsize=(fig_w_inches, fig_h_inches), dpi=dpi)
    ax.axis("off")
    ax.set_xlim(0, X_R + W + 1.0)
    ax.set_ylim(0, H_units + top_margin)

    y_top    = H_units + top_margin - 0.4
    y_ct     = y_top - title_margin
    y_branch_top = y_ct - (ct_block_h + mid_gap)
    y_concat = y_branch_top - (branches_h + mid_gap)
    y_model  = y_concat - (concat_h + mid_gap)

   
    ax.text(0.6, y_top, title, fontsize=16, fontweight="bold", ha="left", va="center")

    
    _box(ax, X_L, y_ct + 0.1, "Input Data", w=W - 1.0, fc="#eef7ff", wrap_chars=wrap_chars)
    _box(ax, X_C, y_ct, "ColumnTransformer\n(split by type)", w=W, fc="#eef7ff", wrap_chars=wrap_chars)
    _arrow(ax, (X_L + (W - 1.0), y_ct - 0.25), (X_C, y_ct - 0.25))

    
    yL = y_branch_top
    b_num_imp  = _box(ax, X_L, yL, "Impute (median)", w=W, fc="#f1fff1", ec="#6bb56b", wrap_chars=wrap_chars); yL = b_num_imp[1] - GAP_V
    b_num_info = _box(ax, X_L, yL, num_title,        w=W, fc="#f1fff1", ec="#6bb56b", wrap_chars=wrap_chars); yL = b_num_info[1] - GAP_V
    b_num_scl  = _box(ax, X_L, yL, "StandardScaler", w=W, fc="#f1fff1", ec="#6bb56b", wrap_chars=wrap_chars)

   
    yR = y_branch_top
    b_cat_imp  = _box(ax, X_R, yR, "Impute (mode)",  w=W, fc="#fff8e8", ec="#d9a441", wrap_chars=wrap_chars); yR = b_cat_imp[1] - GAP_V
    b_cat_info = _box(ax, X_R, yR, cat_title,        w=W, fc="#fff8e8", ec="#d9a441", wrap_chars=wrap_chars); yR = b_cat_info[1] - GAP_V
    b_cat_ohe  = _box(ax, X_R, yR, f"OneHotEncoder\n→ {ohe_dim} features", w=W, fc="#fff8e8", ec="#d9a441", wrap_chars=wrap_chars)

  
    _arrow(ax, (X_C + W/2, y_ct - 0.4), (X_R + W/2, b_cat_imp[1] + b_cat_imp[3]))
    _arrow(ax, (X_C,        y_ct - 0.4), (X_L + W/2, b_num_imp[1] + b_num_imp[3]))


    _box(ax, X_C, y_concat, "Concatenate\n(Numeric + One-hot)", w=W, fc="#eef7ff", wrap_chars=wrap_chars)
    _arrow(ax, (X_L + W/2, b_num_scl[1]), (X_C + W/2, y_concat))
    _arrow(ax, (X_R + W/2, b_cat_ohe[1]), (X_C + W/2, y_concat))


    model = pipe.named_steps["model"]
    mdl_text = ("RandomForestClassifier\n(400 trees, random_state=42)"
                if type(model).__name__ == "RandomForestClassifier"
                else "LogisticRegression\n(max_iter=500)")
    _box(ax, X_R, y_model, mdl_text, w=W, fc="#eef6ff", ec="#5a8fd8", wrap_chars=wrap_chars)
    _arrow(ax, (X_C + W, y_concat - 0.4), (X_R, y_model - 0.2))


    total_feats = len(numeric_cols) + ohe_dim
    ax.text(X_C + W/2, y_concat - 0.18, f"Total engineered features: {total_feats}",
            ha="center", va="top", fontsize=10, color="#444")

    
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    base, _ = os.path.splitext(save_path)
    fig.savefig(base + ".svg", bbox_inches="tight")
    plt.close(fig)

draw_pipeline_flow_png(
    pipe_logreg,
    "Pipeline Flow – Logistic Regression",
    os.path.join(out_dir, "pipeline_logreg.png"),
    numeric_cols, categorical_cols
)
draw_pipeline_flow_png(
    pipe_rf,
    "Pipeline Flow – Random Forest",
    os.path.join(out_dir, "pipeline_random_forest.png"),
    numeric_cols, categorical_cols
)


pred_lr = pipe_logreg.predict(X_test)
pred_rf = pipe_rf.predict(X_test)


def print_model_metrics_console(y_true, y_pred, model_name: str):
    """Pretty-print key metrics + confusion matrix + classification report to stdout."""
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y_true, y_pred, labels=sorted(pd.unique(y_true)))

    print("="*88)
    print(f"{model_name} — Summary")
    print("-"*88)
    print(f"Accuracy               : {acc:.4f}")
    print(f"Balanced Accuracy      : {bal:.4f}")
    print(f"Precision (macro)      : {prec:.4f}")
    print(f"Recall    (macro)      : {rec:.4f}")
    print(f"F1-score  (macro)      : {f1:.4f}")

    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    print("="*88)


print_model_metrics_console(y_test, pred_lr, "Logistic Regression")
print_model_metrics_console(y_test, pred_rf, "Random Forest")


def collect_metrics(y_true, y_pred, name):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

metrics_df = pd.DataFrame([
    collect_metrics(y_test, pred_lr, "LogisticRegression"),
    collect_metrics(y_test, pred_rf, "RandomForest")
])
metrics_df.to_csv(os.path.join(out_dir, "model_metrics.csv"), index=False)

with open(os.path.join(out_dir, "classification_report_logreg.txt"), "w") as f:
    f.write(classification_report(y_test, pred_lr, zero_division=0))
with open(os.path.join(out_dir, "classification_report_rf.txt"), "w") as f:
    f.write(classification_report(y_test, pred_rf, zero_division=0))

fig, ax = plt.subplots(figsize=(8, 5))
bar_w = 0.25
x = np.arange(len(metrics_df))
ax.bar(x - bar_w, metrics_df["accuracy"], width=bar_w, label="Accuracy")
ax.bar(x,           metrics_df["precision_macro"], width=bar_w, label="Precision (macro)")
ax.bar(x + bar_w,   metrics_df["recall_macro"],    width=bar_w, label="Recall (macro)")
ax.set_xticks(x)
ax.set_xticklabels(metrics_df["model"])
ax.set_ylim(0, 1)
ax.set_title("Model Performance")
ax.legend()
for i, v in enumerate(metrics_df["accuracy"].values):
    ax.text(i - bar_w, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
for i, v in enumerate(metrics_df["precision_macro"].values):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
for i, v in enumerate(metrics_df["recall_macro"].values):
    ax.text(i + bar_w, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
fig.tight_layout()
save_fig(fig, os.path.join(out_dir, "metrics_bars.png"))

def plot_cm(cm, classes, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticklabels(classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.subplots_adjust(left=0.22, bottom=0.25, right=0.98, top=0.90)
    save_fig(fig, out_path)

classes = sorted(pd.unique(y_test))
cm_lr = confusion_matrix(y_test, pred_lr, labels=classes)
cm_rf = confusion_matrix(y_test, pred_rf, labels=classes)
plot_cm(cm_lr, classes, "Confusion Matrix – Logistic Regression", os.path.join(out_dir, "confusion_matrix_logreg.png"))
plot_cm(cm_rf, classes, "Confusion Matrix – Random Forest", os.path.join(out_dir, "confusion_matrix_rf.png"))

fig, ax = plt.subplots(figsize=(7, 4))
y.value_counts().iloc[::-1].plot(kind="barh", ax=ax)
ax.set_title("Target Class Distribution")
ax.set_xlabel("Count")
fig.tight_layout()
save_fig(fig, os.path.join(out_dir, "target_class_distribution.png"))

if len(numeric_cols) >= 2:
    corr = df[numeric_cols].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(max(6, 0.5*len(numeric_cols)), max(5, 0.5*len(numeric_cols))))
    cax = ax.imshow(corr.values, vmin=-1, vmax=1)
    ax.set_title("Numeric Feature Correlation")
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(numeric_cols, fontsize=8)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, "correlation_heatmap.png"))


prep = pipe_rf.named_steps["prep"]
rf = pipe_rf.named_steps["model"]

num_names = list(numeric_cols)
ohe = prep.named_transformers_["cat"].named_steps["onehot"]
cats = getattr(ohe, "categories_", [])
ohe_feature_names = []
for col_name, cats_for_col in zip(categorical_cols, cats):
    ohe_feature_names.extend([f"{col_name}__{c}" for c in cats_for_col])

all_names = num_names + ohe_feature_names
min_len = min(len(all_names), len(rf.feature_importances_))
fi_raw = pd.Series(rf.feature_importances_[:min_len], index=all_names[:min_len]).sort_values(ascending=False)
fi_pct = (fi_raw * 100.0).sort_values(ascending=False)

fi_csv = fi_pct.reset_index()
fi_csv.columns = ["feature", "importance_percent"]
fi_csv["feature_short"] = fi_csv["feature"].apply(lambda s: shorten(str(s), width=80, placeholder="…"))
fi_csv.to_csv(os.path.join(out_dir, "feature_importances_percent.csv"), index=False)

topK = 12
fi = fi_pct.head(topK)[::-1]
fig, ax = plt.subplots(figsize=(14, 8))
ax.barh(range(len(fi)), fi.values)
labels = [shorten(str(name), width=80, placeholder="…") for name in fi.index]
ax.set_yticks(range(len(fi)))
ax.set_yticklabels(labels, fontsize=9)
ax.set_title("Top Feature Importances (Random Forest) – %")
ax.set_xlabel("Importance (%)")
for i, v in enumerate(fi.values):
    ax.text(v, i, f"{v:.1f}%", va="center", ha="left", fontsize=9)
fig.subplots_adjust(left=0.38, right=0.98, top=0.92, bottom=0.12)
save_fig(fig, os.path.join(out_dir, "feature_importances_top.png"))


topfeat_count = 0
for feat in fi_pct.index:
    if topfeat_count >= 6: break
    base_name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(feat))[:80]
    out_png = os.path.join(out_dir, f"feature_{base_name}.png")
    try:
        if feat in df.columns and pd.api.types.is_numeric_dtype(df[feat]):
            fig, ax = plt.subplots(figsize=(6, 4))
            vals = pd.to_numeric(df[feat], errors="coerce").dropna()
            if vals.min() >= 1 and vals.max() <= 5:
                bins = np.arange(0.5, 5.6, 1.0)
                vals.plot(kind="hist", bins=bins, ax=ax)
                ax.set_xticks([1,2,3,4,5])
            else:
                vals.plot(kind="hist", bins=10, ax=ax)
            ax.set_title(f"Distribution: {shorten(feat, 60, placeholder='…')}")
            ax.set_xlabel(feat)
            fig.tight_layout()
            save_fig(fig, out_png)
            topfeat_count += 1
        else:
            col = feat.split("__", 1)[0] if "__" in feat else feat
            if col in df.columns:
                vc = df[col].astype(str).value_counts().head(10)
                if vc.shape[0] > 0:
                    fig, ax = plt.subplots(figsize=(7, 4))
                    vc.iloc[::-1].plot(kind="barh", ax=ax)
                    ax.set_title(f"Top Values: {shorten(col, 60, placeholder='…')}")
                    ax.set_xlabel("Count")
                    fig.tight_layout()
                    save_fig(fig, out_png)
                    topfeat_count += 1
    except Exception:
        continue


eda = df[feature_cols + [target_col]].describe(include="all").transpose()
eda.to_csv(os.path.join(out_dir, "eda_summary.csv"))


print("Done! All artifacts saved in ONE folder:")
print(os.path.abspath(out_dir))
print("\nKey files:")
print("- clean_dataset_full.xlsx  (FULL_CLEANED, AUDIT, TARGET_COUNTS)")
print("- clean_dataset_model_ready.xlsx  (MODEL_READY, AUDIT)")
print("- clean_sample.xlsx")
print("- metrics_bars.png")
print("- confusion_matrix_logreg.png, confusion_matrix_rf.png")
print("- target_class_distribution.png")
print("- correlation_heatmap.png (if numeric cols >= 2)")
print("- feature_importances_top.png, feature_importances_percent.csv")
print("- up to 6 feature_*.png driver charts")
print("- pipeline_logreg.png, pipeline_logreg.svg")
print("- pipeline_random_forest.png, pipeline_random_forest.svg")
print("- model_metrics.csv, classification_report_*.txt, eda_summary.csv")
