import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import random
import re

# ======================================================
# モデルロード（英語版用）
# ======================================================
@st.cache_resource
def load_model():
    model_name = "llm-jp/llm-jp-3-13b-instruct"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,      # GPU条件によって float16 推奨
            device_map="auto",
            trust_remote_code=True,
            use_safetensors=True             # safetensors 対応なら安全
        )
        return tokenizer, model
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

tokenizer, model = load_model()

# ======================================================
# Scenarios (RIDDLE / TRUTH) 英語版
# ======================================================
SCENARIOS = [
    {
        "riddle": "A man enters a bar and asks for a glass of water. The bartender pulls out a gun and points at him. The man says thank you and leaves. Why?",
        "answer": "The man had hiccups; the bartender scared him to cure them."
    },
    {
        "riddle": "A woman looks at a portrait and says: “Brothers and sisters I have none, but that man’s father is my father’s son.” Who is the man in the portrait?",
        "answer": "Her son."
    },
    {
        "riddle": "A man is found hanging in a locked room. The only window is open slightly and the hanging point is too low for a normal hanging. Why is he hanging?",
        "answer": "He tied a rope to a block, stood on it, removed the block, so the block fell and he hanged himself."
    },
]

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
# Yes/No/Irrelevant 判定関数（英語版）
# ======================================================
def ask_model_question(user_question, riddle, answer):
    prompt = f"""### System:
You are the narrator of a “Turtle Soup” style riddle game.
You know the **truth** of the situation below.  
When the user asks a question, answer exactly one of: **Yes**, **No**, or **Irrelevant**.  
No explanation or reasoning.  
### RIDDLE:
{riddle}
### Truth:
"{answer}"
### User Question:
{user_question}
### Assistant:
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
    raw = text[len(prompt):].strip().lower()

    if "yes" in raw:
        return "Yes"
    elif "no" in raw:
        return "No"
    elif "irrelevant" in raw:
        return "Irrelevant"
    else:
        return "Irrelevant"

# ======================================================
# 最終解答採点関数（英語版）
# ======================================================
def evaluate_final_answer(user_answer, true_answer):
    prompt = f"""### System:
You are the grader for a “Turtle Soup” style riddle game.
Compare the **Truth** and the **User’s Final Answer**.
Output an integer from 0 to 100 inclusive (only the integer, no explanation).
### Truth:
"{true_answer}"
### User’s Final Answer:
"{user_answer}"
### Output:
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
    match = re.search(r"\b\d{1,3}\b", text)
    return min(max(int(match.group()) if match else 0, 0), 100)

# ======================================================
# Streamlit UI
# ======================================================
st.title("🧠 Turtle Soup Riddle Game – English Version")
st.markdown("---")
st.write("### The riddle:")
st.info(st.session_state.scenario["riddle"])

user_question = st.text_input("Enter your question:")

if st.button("Ask!") and user_question.strip() and not st.session_state.solved:
    with st.spinner("Thinking..."):
        ans = ask_model_question(
            user_question,
            st.session_state.scenario["riddle"],
            st.session_state.scenario["answer"]
        )
        st.session_state.history.append((user_question, ans))

if st.session_state.history:
    st.subheader("Question history")
    for q, a in reversed(st.session_state.history):
        st.markdown(f"**Q:** {q} → **A:** **{a}**")

st.markdown("---")

st.subheader("Your final answer:")
final_answer = st.text_area("Enter your guess for the truth:", value=st.session_state.final_answer)
st.session_state.final_answer = final_answer

if st.button("Submit final answer!") and final_answer.strip():
    with st.spinner("Checking..."):
        score = evaluate_final_answer(final_answer, st.session_state.scenario["answer"])
        st.markdown(f"### Score: **{score}/100**")
        if score >= 90:
            st.success("🎉 Correct! Well done!")
            st.session_state.solved = True
        elif score >= 70:
            st.warning("🧐 Almost there – you got the main idea but missed some details.")
        elif score >= 40:
            st.info("🤔 You're on the right track but something is off.")
        else:
            st.error("❌ That’s not quite it. Ask more questions and try again.")

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    if st.button("Give up & show truth"):
        st.session_state.solved = True
        st.subheader("💡 Truth:")
        st.success(st.session_state.scenario["answer"])
with col2:
    if st.button("Next riddle"):
        st.session_state.scenario = pick_scenario()
        st.session_state.history = []
        st.session_state.solved = False
        st.session_state.final_answer = ""
        st.experimental_rerun()

if st.session_state.solved:
    st.info("The truth has been revealed! Click “Next riddle” to play again.")
