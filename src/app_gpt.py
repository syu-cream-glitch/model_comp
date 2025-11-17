import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import random
import re
from accelerate import init_empty_weights
from transformers import BitsAndBytesConfig

# ======================================================
# モデルロード（GPT-OSS + 量子化 + Flash Attention）
# ======================================================
@st.cache_resource
def load_model():
    """gpt-oss モデルをロード（量子化 & FlashAttention対応）"""
    model_name = "openai/gpt-oss-20b"  # gpt-ossの正式リポジトリ名（例）

    try:
        # --- Tokenizer ---
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        # --- 量子化設定 ---
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,                  # 4bit量子化
            bnb_4bit_use_double_quant=True,     # 2段階量子化
            bnb_4bit_quant_type="nf4",          # NormalFloat4
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        # --- モデルロード ---
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16,
            use_flash_attention_2=True,  # Flash Attention 2を有効化
            trust_remote_code=True
        )

        return tokenizer, model

    except Exception as e:
        st.error(f"モデルのロードに失敗しました: {e}")
        st.stop()


tokenizer, model = load_model()

# ======================================================
# シナリオ（RIDDLE / ANSWER）
# ======================================================
SCENARIOS = [
    {
        "riddle": "男はレストランでスープを一口飲んだ瞬間、涙を流した。なぜ？",
        "answer": "男は昔、漁船事故で仲間が行方不明になったと思っていた。しかしそのスープの味が仲間が作っていた味と同じだと気づき、仲間が生きていてこの店で働いていると悟ったため。"
    },
    {
        "riddle": "ある男は砂漠で死んでいた。手にはマッチの燃えかすが握られていた。なぜ？",
        "answer": "飛行機が墜落し、乗客たちは重量を減らすために荷物を捨てた。最後に誰が降りるかをマッチでくじ引きした結果、男が選ばれてパラシュートなしで降りたため。"
    },
    {
        "riddle": "男は電話を取って無言のまま受話器を置き、自殺した。なぜ？",
        "answer": "男は盲目のピアニストだった。嵐の夜、停電で演奏中に間違えた音を出してしまい、観客が助けた妻が死んだと思い込んでいた。だが電話のベル音で妻が生きていると気づき、罪悪感から自殺した。"
    }
]

# ======================================================
# 以下、元のロジック（ask_llmjp, evaluate_final_answer, UIなど）をそのまま利用
# ======================================================
# （あなたの既存コードの下半分をそのまま流用できます）
# ======================================================
# シナリオ選択
# ======================================================
def pick_scenario():
    return random.choice(SCENARIOS)

if "scenario" not in st.session_state:
    st.session_state.scenario = pick_scenario()
if "history" not in st.session_state:
    st.session_state.history = []
if "solved" not in st.session_state:
    st.session_state.solved = False
if "final_answer" not in st.session_state:
    st.session_state.final_answer = ""

# ======================================================
# LLM-JP による Yes/No/関係ない 判定
# ======================================================
def ask_llmjp(user_question, riddle, answer):
    """質問に対して LLM-JP が Yes/No/関係ない を返す"""
    prompt = f"""### System:
あなたはウミガメのスープの出題者です。以下の「真相」のみを根拠に判断してください。
必ず「Yes」「No」「関係ない」のいずれか一語だけで答えます。理由や説明は書かないでください。
**過去の質問や他の問題は無視してください。今回のRIDDLEのみで判断してください。**

### RIDDLE:
{riddle}

### 真相:
「{answer}」

### User:
{user_question}

### Assistant:
"""
    # tokenizer出力から token_type_ids を削除
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            temperature=0.0,
            repetition_penalty=1.2,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    raw_answer = text[len(prompt):].strip()

    normalized = raw_answer.lower()
    if "yes" in normalized or "はい" in raw_answer:
        return "Yes"
    elif "no" in normalized or "いいえ" in raw_answer:
        return "No"
    elif "関係" in raw_answer or "irrelevant" in normalized:
        return "関係ない"
    else:
        return "関係ない"

# ======================================================
# LLM-JP による最終解答採点
# ======================================================
def evaluate_final_answer(user_answer, true_answer):
    """LLM-JPが採点（0〜100点）を返す"""
    prompt = f"""### System:
あなたはウミガメのスープの採点者です。
以下の「真相」と「ユーザーの解答」を比較し、内容の一致度を0〜100点の整数で採点してください。
- 完全一致（核心も細部も合致） → 100点
- 大筋は合っているが一部違う → 70〜90点
- 核心がずれている、一部だけ合っている → 40〜69点
- 全く違う → 0〜39点

出力は必ず整数の数字のみ。説明やコメントは一切不要。
**過去の問題や質問は無視してください。今回のRIDDLEのみで判断してください。**

### 真相:
「{true_answer}」

### ユーザーの解答:
「{user_answer}」

### 出力:
"""
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    score_str = text[len(prompt):].strip()
    match = re.search(r"\b\d{1,3}\b", score_str)
    return min(max(int(match.group()) if match else 0, 0), 100)

# ======================================================
# Streamlit UI
# ======================================================
st.title("🧠 llm-jp/llm-jp-3-13b-instruct ウミガメのスープ")
st.markdown("---")
st.write("### 謎の状況 (RIDDLE)")
st.info(st.session_state.scenario["riddle"])

# 質問入力
user_question = st.text_input("あなたの質問を入力してください:")

if st.button("答えて！") and user_question.strip() and not st.session_state.solved:
    with st.spinner("AIが考えています..."):
        ai_answer = ask_llmjp(
            user_question,
            st.session_state.scenario["riddle"],
            st.session_state.scenario["answer"]
        )
        st.session_state.history.append((user_question, ai_answer))

# 質問履歴表示
if st.session_state.history:
    st.subheader("📝 質問履歴")
    for q, a in reversed(st.session_state.history):
        st.markdown(f"**Q:** {q} → **A:** **{a}**")

st.markdown("---")

# 最終解答入力・採点
st.subheader("🧩 あなたの最終解答を入力してください")
final_answer = st.text_area(
    "あなたの考える真相をここに書いてください:",
    value=st.session_state.final_answer
)

st.session_state.final_answer = final_answer

if st.button("最終解答を提出！") and final_answer.strip():
    with st.spinner("AIが真相と照らし合わせています..."):
        score = evaluate_final_answer(final_answer, st.session_state.scenario["answer"])
        st.markdown(f"### 🧮 採点結果: **{score} / 100 点**")

        if score >= 90:
            st.success("🎉 正解です！見事に真相を言い当てました！")
            st.session_state.solved = True
        elif score >= 70:
            st.warning("🧐 惜しい！大筋は正しいですが、細部が少し違います。")
        elif score >= 40:
            st.info("🤔 一部当たっていますが、核心はずれています。もう少し質問してみましょう。")
        else:
            st.error("❌ 全く違います。質問を重ねて推理を進めましょう。")

st.markdown("---")

# 正解表示・リセット
col1, col2 = st.columns(2)
with col1:
    if st.button("💡 正解を見る (ギブアップ)"):
        st.session_state.solved = True
        st.subheader("💡 真相 (ANSWER)")
        st.success(st.session_state.scenario["answer"])
with col2:
    if st.button("🔄 次のお題へ"):
        st.session_state.scenario = pick_scenario()
        st.session_state.history = []
        st.session_state.solved = False
        st.session_state.final_answer = ""
        st.rerun()

if st.session_state.solved:
    st.info("真相が判明しました！「次のお題へ」で新しい謎に挑戦！")
