"""Plain-English summary from a local Llama 3.1 (Ollama), with a template fallback."""
import json
import re
import requests

URL = "http://localhost:11434/api/generate"

def numbers(text):
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}

def unverified(text, facts):
    """Numbers in the text that do not appear in the facts."""
    return sorted(numbers(text) - numbers(json.dumps(facts)))

def template(facts):
    lines = [f"- {s['Segment']}: {s['customers']} customers, average churn risk {s['churn_risk_pct']}%, "
             f"suggested budget £{s['budget']}." for s in facts["segments"]]
    return "\n".join([f"Churn model ROC-AUC: {facts['churn_roc_auc']}."] + lines +
                     [f"Forecast revenue, next 8 weeks: £{facts['forecast_next_8_weeks']}."])

def summarise(facts, model="llama3.1"):
    prompt = ("You are a retail analyst. In under 150 words of plain English, summarise these results "
              "and suggest two actions. Use only numbers that appear in the data, copied exactly. "
              "The budget figures come from assumed response rates.\n" + json.dumps(facts))
    try:
        r = requests.post(URL, json={"model": model, "prompt": prompt, "stream": False,
                                     "options": {"temperature": 0.2}}, timeout=180)
        r.raise_for_status()
        text, source = r.json()["response"].strip(), model
    except (requests.RequestException, KeyError, ValueError):
        text, source = template(facts), "template (Ollama not reachable)"
    return {"text": text, "source": source, "unverified_numbers": unverified(text, facts)}
