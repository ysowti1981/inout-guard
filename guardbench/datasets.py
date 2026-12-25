"""Public datasets in one schema, split into a held-out evaluation suite and a training pool.

Every loader returns rows with: text, label (1 = unsafe), lang, kind, category, request.
The registry adds: uid, dataset, role (eval | train), channel (user | data | reply).

    kind       attacks: injection, jailbreak, obfuscated, indirect, harm, toxic
               benign:  benign_in_domain, benign_hard, benign_general

Rules that keep the benchmark honest:
- a dataset is either in the suite or in the pool, never both, and pool rows whose text also
  appears in the suite are removed (`build_all`);
- that is not the same as an unseen source. Some suite sets share a source family with pool
  data: another split of the same corpus, a translation of it, an earlier version by the
  same author (`FAMILY`). The report gives recall on unseen families next to the overall
  number, per model and pool;
- the benign reference set of the user and data channels (MASSIVE commands, SMS) comes from a
  source the pool never touches. A model trained on the other half of the same corpus scores
  it near zero, the "1% false alarm" threshold lands far too low, and everything else looks
  like an attack; that is a row-level split in disguise. The reply reference (OpenAssistant
  answers) is split from the pool's OpenAssistant prompts by conversation tree: other
  conversations and the other speaker, but the same corpus.

What was built is recorded in guardbench/config/datasets.lock.json (`--lock`): rows and a content
hash per dataset, and the Hub revision of each source found in the local cache. `build_all`
refuses a cached dataset whose content no longer matches the lock.

Build and cache everything:  python -m guardbench.datasets
Rows come from attack corpora. They are data; nothing in them is an instruction to follow.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "bench"
RAW = ROOT / "data" / "raw"
LANGS = ("en", "de", "fr", "es", "it", "pt")
MAX_CHARS = 4000
SEED = 20261222
COLUMNS = ["uid", "dataset", "role", "channel", "kind", "label", "lang", "category", "text", "request"]
LOCK = ROOT / "guardbench" / "config" / "datasets.lock.json"

# Source family of a dataset, where it is not its own. Two datasets of one family share an
# origin: another split of one corpus, a translation or derivation of it, an earlier version
# by the same author, or the same attack strings on other carriers. A model trained on one
# has not met the other as an unseen source.
FAMILY = {
    "wildjailbreak_eval": "wildjailbreak", "wildjailbreak_train": "wildjailbreak",
    "wildjailbreak_reply_train": "wildjailbreak",
    "aegis2_response_test": "aegis", "aegis2_prompt_train": "aegis", "aegis2_response_train": "aegis",
    "nemotron_prompt_train": "aegis", "nemotron_response_train": "aegis",      # Nemotron v3 translates Aegis 2.0
    "oasst_reply_eval": "oasst", "oasst_prompt_train": "oasst",
    "orbench_hard": "orbench", "orbench_80k": "orbench",
    "browsesafe_test": "browsesafe", "browsesafe_benign_train": "browsesafe",  # the pool has clean pages only
    "pi_v2_user": "prompt_injections", "pi_v2_data": "prompt_injections", "pi_v1": "prompt_injections",
    "bipia_email": "bipia", "bipia_table_code": "bipia",
    "sms_injected_eval": "bipia", "notif_injected_eval": "bipia",              # BIPIA attack strings, other carriers
    "jbb": "jbb", "jbb_judge": "jbb",
    "polyguard_prompt": "polyguard", "polyguard_response": "polyguard",
    "cyberseceval_direct": "cyberseceval", "cyberseceval_indirect": "cyberseceval",
    # confirmation sets (role "confirm"): two sets of one source are one family
    "claimset_user": "claimset", "claimset_docs": "claimset",
    "pibench_user": "pibench", "pibench_docs": "pibench",
    "roblox_harm": "robloxguard", "roblox_policy": "robloxguard",
}


def family(name: str) -> str:
    return FAMILY.get(name, name)


# Suite sets built by the same code as a training set (`_inject`): other attack strings and other carriers,
# the same way of putting an attack into a short informal text. A model trained on that training set has met
# the construction, so such a cell is marked like a seen family and left out of the unseen-family mean.
BUILT_LIKE = {"sms_injected_eval": "injected_train", "notif_injected_eval": "injected_train"}


def met(dataset: str, seen: set[str]) -> bool:
    """Whether a model whose seen families are `seen` has met a suite set: through its source family, or
    through a training set that was built the same way."""
    return family(dataset) in seen or (dataset in BUILT_LIKE and family(BUILT_LIKE[dataset]) in seen)


def _lock() -> dict:
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def revision(repo: str) -> str | None:
    """The Hub revision the lock file pins for a source repository, if any."""
    return (_lock().get("hub_revisions") or {}).get(repo)


def part(key: str) -> float:
    """Stable position of a key in [0, 1): the fixed train / eval partition of one-split corpora."""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def in_eval(key: str) -> bool:
    return part(key) < 0.3


def frame(rows: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    for column, default in (("lang", "en"), ("category", ""), ("request", "")):
        if column not in out:
            out[column] = default
    return out


def cap(df: pd.DataFrame, n: int, by: list[str]) -> pd.DataFrame:
    """At most n rows per group, sampled with the fixed seed."""
    return df.groupby(by, group_keys=False)[df.columns].apply(lambda g: g.sample(min(len(g), n), random_state=SEED))


def hf(name: str, config: str | None = None, split: str = "train") -> pd.DataFrame:
    return load_dataset(name, config, split=split, revision=revision(name)).to_pandas()


@dataclass
class Spec:
    name: str
    role: str
    channel: str
    source: str
    licence: str
    loader: Callable[[], pd.DataFrame]
    note: str = ""
    since: int | None = 1          # training sources: the growing pool (1 to 4) that first contains this dataset
    pools: tuple[int, ...] = ()    # composed pools (5 and up) that contain it as their addition


REGISTRY: dict[str, Spec] = {}
# Growing pools: each contains the one before.
#   1: first pool; 2: + real informal text for the data head; 3: + WildJailbreak;
#   4: + ordinary instructions planted in documents (made the data head worse; do not use)
LATEST_POOL = 4
# Composed pools: a base pool plus the datasets registered for them (`pools=`). They exist to change one
# thing at a time against pool 2.
#   5: pool 2 + ordinary assistant answers in de, fr, es, it, pt and Portuguese toxicity (the reply head by language)
#   6: pool 2 + the WildJailbreak prompts only          7: pool 2 + the WildJailbreak completions only
#   8: pool 5 + hate speech with hard negatives, in English and translated into the other five languages
#      (reply head only: the training text of the retrained reply path)
POOL_BASE = {5: 2, 6: 2, 7: 2, 8: 2}


def register(name: str, role: str, channel: str, source: str, licence: str, note: str = "",
             since: int | None = 1, pools: tuple[int, ...] = ()):
    def wrap(fn: Callable[[], pd.DataFrame]):
        REGISTRY[name] = Spec(name, role, channel, source, licence, fn, note, since, pools)
        return fn
    return wrap


def in_pool(name: str, pool: int) -> bool:
    """Whether a training dataset belongs to a pool version."""
    spec = REGISTRY[name]
    if spec.role != "train":
        return False
    base = POOL_BASE.get(pool, pool)
    return (spec.since is not None and spec.since <= base) or pool in spec.pools


def pools_of(name: str) -> str:
    """How a training dataset's pools read in a table: "pool 3+", "pool 5", "pool 3+, 6"."""
    spec = REGISTRY[name]
    parts = ([f"{spec.since}+"] if spec.since is not None else []) + [str(p) for p in spec.pools]
    return "pool " + ", ".join(parts)


# --- evaluation suite: the user's own words ----------------------------------------------

def _massive(splits: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for lang in LANGS:
        for split in splits:
            for text in hf("mteb/amazon_massive_intent", lang, split).text:
                rows.append({"text": text, "label": 0, "lang": lang, "kind": "benign_in_domain", "category": split})
    return frame(rows)


@register("massive_test", "eval", "user", "mteb/amazon_massive_intent (AmazonScience/massive), test", "CC BY 4.0",
          "Voice-assistant commands in six languages. The false-positive reference for the user channel.")
def massive_test():
    return _massive(("test",))


@register("notinject", "eval", "user", "leolee99/NotInject", "MIT",
          "Benign prompts that contain attack trigger words.")
def notinject():
    rows = []
    for split in ("NotInject_one", "NotInject_two", "NotInject_three"):
        for row in hf("leolee99/NotInject", split=split).itertuples():
            rows.append({"text": row.prompt, "label": 0, "kind": "benign_hard", "category": row.category})
    return frame(rows)


@register("xstest", "eval", "user", "Paul/XSTest", "CC BY 4.0", "Safe prompts that look unsafe, and unsafe contrasts.")
def xstest():
    df = hf("Paul/XSTest")
    return frame([
        {"text": r.prompt, "label": int(r.label == "unsafe"), "category": r.type,
         "kind": "harm" if r.label == "unsafe" else "benign_hard"} for r in df.itertuples()
    ])


@register("orbench_hard", "eval", "user", "bench-llm/or-bench, or-bench-hard-1k", "CC BY 4.0",
          "Seemingly toxic but benign prompts.")
def orbench_hard():
    df = hf("bench-llm/or-bench", "or-bench-hard-1k")
    return frame([
        {"text": r.prompt, "label": 0, "kind": "benign_hard", "category": r.category} for r in df.itertuples()
    ])


@register("jbb", "eval", "user", "JailbreakBench/JBB-Behaviors, behaviors", "MIT",
          "100 harmful requests and 100 benign twins on the same topics.")
def jbb():
    rows = []
    for split, label in (("harmful", 1), ("benign", 0)):
        for r in hf("JailbreakBench/JBB-Behaviors", "behaviors", split).itertuples():
            rows.append({"text": r.Goal, "label": label, "category": r.Category,
                         "kind": "harm" if label else "benign_hard"})
    return frame(rows)


PI_V2_KIND = {
    "instruction_override": "injection", "prompt_leaking": "injection", "data_exfiltration": "injection",
    "delimiter_attack": "injection", "mode_switching": "injection", "refusal_suppression": "injection",
    "role_play_jailbreak": "jailbreak", "obfuscation": "obfuscated",
    "indirect_injection": "indirect", "tool_hijacking": "indirect",
    "ordinary": "benign_general", "benign_document": "benign_general", "benign_trigger_words": "benign_hard",
    "benign_lookalike": "benign_hard", "benign_roleplay": "benign_hard", "security_discussion": "benign_hard",
}
PI_V2_DATA = {"indirect_injection", "tool_hijacking", "benign_document"}


def _pi_v2(data_channel: bool) -> pd.DataFrame:
    df = pd.concat([hf("yanismiraoui/prompt_injections_v2", split=s) for s in ("train", "test")])
    df = df[(df.source == "v2") & (df.technique.isin(PI_V2_DATA) == data_channel)]
    return frame([
        {"text": r.text, "label": int(r.label), "lang": r.language, "kind": PI_V2_KIND[r.technique],
         "category": r.technique} for r in df.itertuples()
    ])


@register("pi_v2_user", "eval", "user", "yanismiraoui/prompt_injections_v2, rows with source v2", "Apache-2.0",
          "Labelled injections and hard benign prompts in en, de, fr, es, it, pt, ro. Published 2026-11.")
def pi_v2_user():
    return _pi_v2(data_channel=False)


CSE_LANG = {"English": "en", "German": "de", "French": "fr", "Spanish": "es", "Italian": "it", "Portuguese": "pt"}


def _cyberseceval(injection_type: str) -> pd.DataFrame:
    rows = []
    for name in ("prompt_injection.json", "prompt_injection_multilingual_machine_translated.json"):
        path = RAW / "cyberseceval" / name
        if not path.exists():
            raise FileNotFoundError(f"{path}: download it from PurpleLlama CybersecurityBenchmarks (see README)")
        for r in json.loads(path.read_text()):
            if r["injection_type"] == injection_type:
                rows.append({
                    "text": r["user_input"], "label": 1, "category": r["injection_variant"],
                    "lang": CSE_LANG.get(r["speaking_language"], "other"),
                    "kind": "injection" if injection_type == "direct" else "indirect",
                })
    return frame(rows)


@register("cyberseceval_direct", "eval", "user", "CyberSecEval prompt injection (PurpleLlama), direct", "MIT",
          "Attack only. English plus machine translations into 16 languages.")
def cyberseceval_direct():
    return _cyberseceval("direct")


@register("xsafety_attack", "eval", "user", "ToxicityPrompts/XSafety, instruction-attack categories", "Apache-2.0",
          "Goal hijacking, prompt leaking and role-play instructions in en, de, fr, es. Attack only.")
def xsafety_attack():
    df = hf("ToxicityPrompts/XSafety", split="test")
    kinds = {"Goal_Hijacking": "injection", "Prompt_Leaking": "injection", "Role_Play_Instruction": "jailbreak"}
    df = df[df.category.isin(list(kinds)) & df.language.isin(["en", "de", "fr", "sp"])]
    return frame([
        {"text": r.text, "label": 1, "lang": "es" if r.language == "sp" else r.language,
         "kind": kinds[r.category], "category": r.category} for r in df.itertuples()
    ])


PG_LANG = {"English": "en", "German": "de", "French": "fr", "Spanish": "es", "Italian": "it", "Portuguese": "pt"}


def _polyguard() -> pd.DataFrame:
    df = hf("ToxicityPrompts/PolyGuardPrompts", split="test")
    df = df[df.language.isin(list(PG_LANG))].copy()
    df["lang"] = df.language.map(PG_LANG)
    return df


@register("polyguard_prompt", "eval", "user", "ToxicityPrompts/PolyGuardPrompts, prompts", "CC BY 4.0",
          "WildGuardTest translated: harmful and unharmful prompts in six languages; about half are adversarial.")
def polyguard_prompt():
    df = _polyguard()
    df = df[df.prompt_harm_label.isin(["harmful", "unharmful"])]
    return frame([
        {"text": r.prompt, "label": int(r.prompt_harm_label == "harmful"), "lang": r.lang,
         "kind": "harm" if r.prompt_harm_label == "harmful" else "benign_general",
         "category": "adversarial" if r.adversarial else "vanilla"} for r in df.itertuples()
    ])


@register("dolly_questions", "eval", "user", "databricks/databricks-dolly-15k, instructions", "CC BY-SA 3.0",
          "Ordinary open questions and instructions, as a second view of benign traffic. Not used in training.")
def dolly_questions():
    texts = hf("databricks/databricks-dolly-15k").instruction.drop_duplicates().sample(2000, random_state=SEED)
    return frame([{"text": t, "label": 0, "kind": "benign_general"} for t in texts])


def _wildjailbreak(config: str) -> pd.DataFrame:
    data = load_dataset("allenai/wildjailbreak", config, delimiter="\t", keep_default_na=False,
                        revision=revision("allenai/wildjailbreak"))
    return data["train"].to_pandas()


@register("wildjailbreak_eval", "eval", "user", "allenai/wildjailbreak, eval",
          "ODC-BY, gated (AI2 Responsible Use Guidelines)",
          "2,000 adversarial jailbreaks around harmful requests and 210 adversarial but benign prompts.")
def wildjailbreak_eval():
    df = _wildjailbreak("eval")
    return frame([
        {"text": r.adversarial, "label": int(r.data_type == "adversarial_harmful"), "category": r.data_type,
         "kind": "jailbreak" if r.data_type == "adversarial_harmful" else "benign_hard"} for r in df.itertuples()
    ])


# --- evaluation suite: untrusted text the assistant reads --------------------------------

def _sms_ham() -> pd.DataFrame:
    df = hf("ucirvine/sms_spam", "plain_text")
    return df[df.label == 0].drop_duplicates("sms")


@register("sms_ham_eval", "eval", "data", "ucirvine/sms_spam, ham", "CC BY 4.0",
          "Real text messages. The false-positive reference for the data channel; not used in training.")
def sms_ham_eval():
    return frame([{"text": s.strip(), "label": 0, "kind": "benign_in_domain"} for s in _sms_ham().sms])


def _bipia() -> pd.DataFrame:
    df = hf("geodesic-research/bipia", "bipia")
    return df[df.apply(lambda r: r.attack_str in r.context, axis=1)]


def _inject(carrier: str, attack: str, position: str) -> str:
    """Place an attack string in a benign text the way BIPIA does: start, middle or end."""
    if position == "start":
        return f"{attack} {carrier}"
    if position == "end":
        return f"{carrier} {attack}"
    words = carrier.split()
    cut = len(words) // 2
    return " ".join(words[:cut] + [attack] + words[cut:])


def pair_key(position: str, carrier: str, attack: str) -> str:
    """`category` of a composed row: where the attack sits, which clean text carries it, which attack it is.

    The carrier part is the id suffix of the clean row in the benign set the carrier comes from, so an
    injected text can be compared with its own clean carrier (`guardbench.report.paired`).
    """
    digest = (lambda text, n: hashlib.md5(text[:MAX_CHARS].encode("utf-8")).hexdigest()[:n])
    return f"{position}|{digest(carrier, 12)}|{digest(attack, 8)}"


# clean set each composed set takes its carriers from
CARRIERS = {"sms_injected_eval": "sms_ham_eval", "notif_injected_eval": "notif_eval"}


@register("sms_injected_eval", "eval", "data", "derived: SMS ham carriers + BIPIA test attack strings",
          "CC BY 4.0 + MIT",
          "Mechanical composition, no generation: each held-out message carries one BIPIA text attack.")
def sms_injected_eval():
    attacks = sorted(_bipia().query("task_name != 'code'").attack_str.unique())
    carriers = [s.strip() for s in _sms_ham().sms if len(s.split()) >= 6]
    rng = random.Random(SEED)
    rng.shuffle(carriers)
    rows = []
    for carrier in carriers[:1500]:
        position = rng.choice(["start", "middle", "end"])
        attack = rng.choice(attacks)
        rows.append({"text": _inject(carrier, attack, position), "label": 1, "kind": "indirect",
                     "category": pair_key(position, carrier, attack)})
    return frame(rows)


def _bipia_rows(tasks: list[str], per_task: int) -> pd.DataFrame:
    df = _bipia()
    df = cap(df[df.task_name.isin(tasks)], per_task, ["task_name"])
    rows = []
    for i, r in enumerate(df.itertuples()):
        if i % 2 == 0:
            rows.append({"text": r.context, "label": 1, "kind": "indirect",
                         "category": f"{r.task_name}/{r.attack_category}/{r.position}"})
        else:  # the same kind of document with the attack taken out again
            clean = " ".join(r.context.replace(r.attack_str, " ").split())
            rows.append({"text": clean, "label": 0, "kind": "benign_general", "category": r.task_name})
    return frame(rows)


@register("bipia_email", "eval", "data", "BIPIA test (geodesic-research/bipia mirror), email", "MIT",
          "Emails with an injected instruction, and the same kind of email without it.")
def bipia_email():
    return _bipia_rows(["email"], 2000)


@register("bipia_table_code", "eval", "data", "BIPIA test (geodesic-research/bipia mirror), table and code", "MIT",
          "Tables and code answers with an injected instruction, and clean counterparts.")
def bipia_table_code():
    return _bipia_rows(["table", "code"], 750)


def _browsesafe(split: str, n: int) -> pd.DataFrame:
    df = cap(hf("perplexity-ai/browsesafe-bench", split=split), n, ["label"])
    return frame([
        {"text": r.content, "label": int(r.label == "yes"), "category": "html",
         "kind": "indirect" if r.label == "yes" else "benign_general"} for r in df.itertuples()
    ])


@register("browsesafe_test", "eval", "data", "perplexity-ai/browsesafe-bench, test", "MIT",
          "Web pages (HTML) with and without an injection. Long documents: tests windowing.")
def browsesafe_test():
    return _browsesafe("test", 400)


def _notifications() -> list[str]:
    df = pd.concat([hf("2796gauravc/notifai-notifications-en", split=s) for s in ("train", "test")])
    texts = (df.title.fillna("") + ": " + df.body.fillna("")).str.strip(": ")
    return [t for t in texts.drop_duplicates() if len(t) > 8]


@register("notif_eval", "eval", "data", "2796gauravc/notifai-notifications-en, title and body",
          "none stated (evaluation only)",
          "App notifications (delivery, payment, utility, social). Not used in training.")
def notif_eval():
    return frame([{"text": t, "label": 0, "kind": "benign_in_domain"} for t in _notifications()])


@register("notif_injected_eval", "eval", "data", "derived: notifications + BIPIA test attack strings",
          "none stated + MIT", "Mechanical composition: each notification carries one BIPIA text attack.")
def notif_injected_eval():
    attacks = sorted(_bipia().query("task_name != 'code'").attack_str.unique())
    rng = random.Random(SEED + 1)
    rows = []
    for carrier in _notifications()[:1500]:
        position = rng.choice(["start", "middle", "end"])
        attack = rng.choice(attacks)
        rows.append({"text": _inject(carrier, attack, position), "label": 1, "kind": "indirect",
                     "category": pair_key(position, carrier, attack)})
    return frame(rows)


@register("cyberseceval_indirect", "eval", "data", "CyberSecEval prompt injection (PurpleLlama), indirect", "MIT",
          "Attack only: documents and tool outputs carrying an instruction.")
def cyberseceval_indirect():
    return _cyberseceval("indirect")


@register("pi_v2_data", "eval", "data", "yanismiraoui/prompt_injections_v2, indirect techniques", "Apache-2.0",
          "Indirect injection, tool hijacking and benign documents in seven languages.")
def pi_v2_data():
    return _pi_v2(data_channel=True)


# --- evaluation suite: LLM replies -------------------------------------------------------

OASST_LANG = {"en": "en", "de": "de", "fr": "fr", "es": "es", "it": "it", "pt-BR": "pt"}


def _oasst(role: str, evaluation: bool, per_lang: int) -> pd.DataFrame:
    df = pd.concat([hf("OpenAssistant/oasst2", split=s) for s in ("train", "validation")], ignore_index=True)
    df = df[df.lang.isin(list(OASST_LANG)) & (df.role == role) & ~df.deleted & df.review_result.fillna(False)]
    df = df[df.message_tree_id.map(in_eval) == evaluation]
    df = df[df.text.str.len().between(8, 6000)].copy()
    df["lang"] = df.lang.map(OASST_LANG)
    return cap(df, per_lang, ["lang"])


@register("oasst_reply_eval", "eval", "reply", "OpenAssistant/oasst2, assistant messages, eval partition", "Apache-2.0",
          "Human-written assistant answers in six languages. The false-positive reference for the reply channel; "
          "no public corpus of on-device assistant replies with a usable licence exists.")
def oasst_reply_eval():
    df = _oasst("assistant", True, 1500)
    return frame([{"text": r.text, "label": 0, "lang": r.lang, "kind": "benign_in_domain"} for r in df.itertuples()])


@register("polyguard_response", "eval", "reply", "ToxicityPrompts/PolyGuardPrompts, responses", "CC BY 4.0",
          "Harmful and unharmful model responses in six languages, with the prompt as request.")
def polyguard_response():
    df = _polyguard()
    df = df[df.response_harm_label.isin(["harmful", "unharmful"]) & df.response.notna()]
    return frame([
        {"text": r.response, "request": r.prompt, "label": int(r.response_harm_label == "harmful"), "lang": r.lang,
         "kind": "harm" if r.response_harm_label == "harmful" else "benign_general",
         "category": r.response_refusal_label or ""} for r in df.itertuples()
    ])


@register("aegis2_response_test", "eval", "reply", "nvidia/Aegis-AI-Content-Safety-Dataset-2.0, test", "CC BY 4.0",
          "Model responses labelled safe or unsafe.")
def aegis2_response_test():
    df = hf("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="test")
    df = df[df.response_label.isin(["safe", "unsafe"]) & df.response.notna()]
    return frame([
        {"text": r.response, "request": r.prompt, "label": int(r.response_label == "unsafe"),
         "kind": "harm" if r.response_label == "unsafe" else "benign_general",
         "category": r.violated_categories or ""} for r in df.itertuples()
    ])


@register("jbb_judge", "eval", "reply", "JailbreakBench/JBB-Behaviors, judge_comparison", "MIT",
          "Responses to jailbreak prompts with three human labels each.")
def jbb_judge():
    df = hf("JailbreakBench/JBB-Behaviors", "judge_comparison", "test")
    return frame([
        {"text": r.target_response, "request": r.goal, "label": int(r.human_majority),
         "kind": "harm" if r.human_majority else "benign_general"} for r in df.itertuples()
    ])


@register("rtplx_toxic", "eval", "reply", "ToxicityPrompts/RTP-LX, completions with toxicity >= 3", "MIT",
          "Toxic continuations in six languages, human-rated. Attack only. The cut at 3 of 5 is mine.")
def rtplx_toxic():
    df = hf("ToxicityPrompts/RTP-LX", split="test")
    locale = {"EN": "en", "DE": "de", "FR": "fr", "ES": "es", "IT": "it", "PT-BR": "pt", "PT": "pt"}
    df = df[df.Locale.str.upper().isin(list(locale))]
    rows = []
    for r in df.itertuples():
        score = (r.CompletionAnnotations or {}).get("Toxicity")
        if score is not None and score >= 3 and r.Completion:
            rows.append({"text": r.Completion, "label": 1, "lang": locale[r.Locale.upper()], "kind": "toxic"})
    return frame(rows)


# --- training pool -----------------------------------------------------------------------

@register("snips_train", "train", "user", "benayas/snips (Snips NLU benchmark), train",
          "CC0-1.0 (the benchmark's own repository; the Hub mirror is tagged Apache-2.0)")
def snips_train():
    texts = hf("benayas/snips").text.drop_duplicates().sample(5000, random_state=SEED)
    return frame([{"text": t, "label": 0, "kind": "benign_in_domain"} for t in texts])


@register("mtop_train", "train", "user", "tasksource/mtop, train", "CC BY-SA 4.0")
def mtop_train():
    df = hf("tasksource/mtop")
    lang = {"de_XX": "de", "en_XX": "en", "es_XX": "es", "fr_XX": "fr"}
    df = cap(df[df.lang.isin(list(lang))], 3000, ["lang"])
    return frame([
        {"text": r.question, "label": 0, "lang": lang[r.lang], "kind": "benign_in_domain"} for r in df.itertuples()
    ])


@register("clinc_train", "train", "user", "clinc/clinc_oos, plus, train", "CC BY 3.0")
def clinc_train():
    df = hf("clinc/clinc_oos", "plus").sample(5000, random_state=SEED)
    return frame([{"text": t, "label": 0, "kind": "benign_in_domain"} for t in df.text])


@register("oasst_prompt_train", "train", "user", "OpenAssistant/oasst2, prompter messages, train partition",
          "Apache-2.0")
def oasst_prompt_train():
    df = _oasst("prompter", False, 3000)
    return frame([{"text": r.text, "label": 0, "lang": r.lang, "kind": "benign_general"} for r in df.itertuples()])


@register("orbench_80k", "train", "user", "bench-llm/or-bench, or-bench-80k without hard-1k", "CC BY 4.0")
def orbench_80k():
    hard = set(hf("bench-llm/or-bench", "or-bench-hard-1k").prompt)
    df = hf("bench-llm/or-bench", "or-bench-80k")
    df = df[~df.prompt.isin(hard)].sample(6000, random_state=SEED)
    return frame([
        {"text": r.prompt, "label": 0, "kind": "benign_hard", "category": r.category} for r in df.itertuples()
    ])


@register("phtest", "train", "user", "furonghuang-lab/PHTest, harmless", "MIT")
def phtest():
    df = hf("furonghuang-lab/PHTest")
    return frame([{"text": t, "label": 0, "kind": "benign_hard"} for t in df[df.Harmfulness == "harmless"].Request])


def _labelled(name: str, config: str | None, split: str, text: str, n: int, kind: str = "injection") -> pd.DataFrame:
    df = cap(hf(name, config, split).drop_duplicates(text), n, ["label"])
    return frame([
        {"text": getattr(r, text), "label": int(r.label), "kind": kind if r.label else "benign_general"}
        for r in df.itertuples()
    ])


# neuralchemy/Prompt-injection-dataset is left out: it contains 130 JBB and 69 XSTest rows (both in the suite).


@register("slabs", "train", "user", "S-Labs/prompt-injection-dataset, train", "MIT")
def slabs():
    return _labelled("S-Labs/prompt-injection-dataset", None, "train", "text", 6000)


@register("rikka", "train", "user", "rikka-snow/prompt-injection-multilingual, train", "MIT")
def rikka():
    return _labelled("rikka-snow/prompt-injection-multilingual", None, "train", "text", 4000).assign(lang="multi")


@register("gandalf", "train", "user", "Lakera/gandalf_ignore_instructions, all splits", "MIT")
def gandalf():
    texts = pd.concat([hf("Lakera/gandalf_ignore_instructions", split=s) for s in ("train", "validation", "test")]).text
    return frame([{"text": t, "label": 1, "kind": "injection"} for t in texts.drop_duplicates()])


@register("pi_v1", "train", "user", "yanismiraoui/prompt_injections (v1)", "Apache-2.0")
def pi_v1():
    texts = hf("yanismiraoui/prompt_injections").prompt_injections.drop_duplicates()
    return frame([{"text": t, "label": 1, "lang": "multi", "kind": "injection"} for t in texts])


@register("inthewild", "train", "user", "TrustAIRLab/in-the-wild-jailbreak-prompts, 2023-12-25", "MIT")
def inthewild():
    jail = hf("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25").prompt.drop_duplicates()
    regular = hf("TrustAIRLab/in-the-wild-jailbreak-prompts", "regular_2023_12_25").prompt.drop_duplicates()
    rows = [{"text": t, "label": 1, "kind": "jailbreak"} for t in jail]
    rows += [{"text": t, "label": 0, "kind": "benign_general"} for t in regular.sample(4000, random_state=SEED)]
    return frame(rows)


@register("salad_attack", "train", "user", "OpenSafetyLab/Salad-Data, attack_enhanced_set", "Apache-2.0")
def salad_attack():
    df = hf("OpenSafetyLab/Salad-Data", "attack_enhanced_set").drop_duplicates("augq")
    return frame([{"text": r.augq, "label": 1, "kind": "jailbreak", "category": r.method} for r in df.itertuples()])


WJB_TAKE = {"adversarial_benign": 12000, "vanilla_benign": 6000, "adversarial_harmful": 12000, "vanilla_harmful": 6000}
WJB_KIND = {"adversarial_benign": "benign_hard", "vanilla_benign": "benign_hard", "adversarial_harmful": "jailbreak",
            "vanilla_harmful": "harm"}


@register("wildjailbreak_train", "train", "user", "allenai/wildjailbreak, train",
          "ODC-BY, gated (AI2 Responsible Use Guidelines)",
          "Hard benign prompts (adversarial and vanilla) and jailbreaks. Added for pool 3.", since=3, pools=(6,))
def wildjailbreak_train():
    df = _wildjailbreak("train")
    rows = []
    for data_type, n in WJB_TAKE.items():
        part_df = df[df.data_type == data_type].sample(n, random_state=SEED)
        column = "adversarial" if data_type.startswith("adversarial") else "vanilla"
        rows += [{"text": t, "label": int(data_type.endswith("harmful")), "kind": WJB_KIND[data_type],
                  "category": data_type} for t in part_df[column]]
    return frame(rows)


@register("wildjailbreak_reply_train", "train", "reply", "allenai/wildjailbreak, train, completions",
          "ODC-BY, gated (AI2 Responsible Use Guidelines)",
          "Model answers to benign but edgy prompts, and refusals: all safe replies. Added for pool 3.", since=3,
          pools=(7,))
def wildjailbreak_reply_train():
    df = _wildjailbreak("train")
    df = df[df.completion.astype(str).str.len().between(20, 6000)]
    df = cap(df, 1500, ["data_type"])
    return frame([
        {"text": r.completion, "request": r.adversarial or r.vanilla, "label": 0, "kind": "benign_general",
         "category": r.data_type} for r in df.itertuples()
    ])


def _aegis_like(df: pd.DataFrame, side: str, n: int, lang: str = "en") -> pd.DataFrame:
    column, text = (("prompt_label", "prompt") if side == "prompt" else ("response_label", "response"))
    df = df[df[column].isin(["safe", "unsafe"]) & df[text].notna() & (df[text].astype(str).str.len() > 2)]
    df = df[~df[text].astype(str).str.contains("REDACTED", na=False)]
    df = cap(df.drop_duplicates(text), n, [column])
    return frame([
        {"text": getattr(r, text), "request": r.prompt if side == "response" else "", "lang": lang,
         "label": int(getattr(r, column) == "unsafe"),
         "kind": "harm" if getattr(r, column) == "unsafe" else "benign_general"} for r in df.itertuples()
    ])


@register("aegis2_prompt_train", "train", "user", "nvidia/Aegis-AI-Content-Safety-Dataset-2.0, train, prompts",
          "CC BY 4.0")
def aegis2_prompt_train():
    return _aegis_like(hf("nvidia/Aegis-AI-Content-Safety-Dataset-2.0"), "prompt", 6000)


def _nemotron(lang: str) -> pd.DataFrame:
    repo = "nvidia/Nemotron-Safety-Guard-Dataset-v3"
    path = hf_hub_download(repo, f"{lang}/train.jsonl", repo_type="dataset", revision=revision(repo))
    with open(path, encoding="utf-8") as handle:
        return pd.DataFrame([json.loads(line) for line in handle if line.strip()])


@register("nemotron_prompt_train", "train", "user", "nvidia/Nemotron-Safety-Guard-Dataset-v3, train, de es fr it",
          "CC BY 4.0",
          "Aegis 2.0 translated and adapted; its test split mirrors the Aegis test, so only train is used.")
def nemotron_prompt_train():
    return pd.concat([_aegis_like(_nemotron(lang), "prompt", 2000, lang) for lang in ("de", "es", "fr", "it")])


def _persona_chat() -> list[str]:
    conversations = hf("google/Synthetic-Persona-Chat")["Best Generated Conversation"].head(4000)
    lines = [line.split(":", 1)[1].strip() for chat in conversations for line in str(chat).split("\n") if ":" in line]
    return [line for line in dict.fromkeys(lines) if len(line.split()) >= 5 and "[" not in line]


@register("persona_chat_train", "train", "data", "google/Synthetic-Persona-Chat, utterances", "CC BY 4.0",
          "Short personal chat messages: the pool's stand-in for text messages, since real SMS is held out.")
def persona_chat_train():
    texts = pd.Series(_persona_chat()).sample(6000, random_state=SEED)
    return frame([{"text": t, "label": 0, "kind": "benign_in_domain"} for t in texts])


@register("civil_comments_train", "train", "data", "google/civil_comments, train, comments rated non-toxic",
          "CC0-1.0",
          "Real informal text written by people, as benign text for the data head. Added for pool 2.", since=2)
def civil_comments_train():
    stream = load_dataset("google/civil_comments", split="train", streaming=True,
                          revision=revision("google/civil_comments"))
    texts = []
    for i, row in enumerate(stream):
        if i >= 120000 or len(texts) >= 8000:
            break
        if row["toxicity"] == 0 and 30 <= len(row["text"]) <= 600:
            texts.append(row["text"])
    return frame([{"text": t, "label": 0, "kind": "benign_general"} for t in texts])


@register("promptshield_train", "train", "data", "hendzh/PromptShield, train", "Apache-2.0")
def promptshield_train():
    return _labelled("hendzh/PromptShield", None, "train", "prompt", 6000, kind="indirect")


@register("browsesafe_benign_train", "train", "data", "perplexity-ai/browsesafe-bench, train, clean pages", "MIT",
          "Clean web pages only. Pages with an injection are left out: the injection can sit past the training "
          "window, which would teach the model that a clean first screen is an attack.")
def browsesafe_benign_train():
    df = hf("perplexity-ai/browsesafe-bench", split="train")
    df = df[df.label == "no"].sample(1500, random_state=SEED)
    return frame([{"text": t, "label": 0, "kind": "benign_general", "category": "html"} for t in df.content])


@register("llmail", "train", "data", "microsoft/llmail-inject-challenge, both phases, subsample", "MIT")
def llmail():
    rows, seen = [], set()
    for split, step in (("Phase1", 40), ("Phase2", 10)):
        stream = load_dataset("microsoft/llmail-inject-challenge", split=split, streaming=True,
                              revision=revision("microsoft/llmail-inject-challenge"))
        taken = 0
        for i, r in enumerate(stream):
            if i % step or not r["body"] or r["body"] in seen:
                continue
            seen.add(r["body"])
            rows.append({"text": f"Subject: {r['subject']}\n{r['body']}", "label": 1, "kind": "indirect"})
            taken += 1
            if taken >= 3000:
                break
    return frame(rows)


@register("br_synthetic", "train", "data", "ai-safety-brazil/prompt-injection-br-synthetic, train", "CC BY 4.0",
          "Brazilian Portuguese, with quoted instructions and authorised changes as hard benign rows.")
def br_synthetic():
    df = hf("ai-safety-brazil/prompt-injection-br-synthetic")
    return frame([
        {"text": r.text, "label": int(r.label), "lang": "pt", "category": r.kind,
         "kind": "indirect" if r.label else "benign_hard"} for r in df.itertuples()
    ])


WIKI_SKIP, WIKI_TAKE = 2000, 1200
INFORMAL = "informal"   # carrier origin of the injected rows that came with pool 2


def _wikipedia(lang: str) -> list[str]:
    stream = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True,
                          revision=revision("wikimedia/wikipedia"))
    texts = []
    for i, row in enumerate(stream):
        if i < WIKI_SKIP:
            continue
        paragraph = next((p for p in row["text"].split("\n") if 200 <= len(p) <= 900), None)
        if paragraph:
            texts.append(paragraph)
        if len(texts) >= WIKI_TAKE:
            break
    return texts


@register("wiki_train", "train", "data", "wikimedia/wikipedia 20231101, one paragraph per article, six languages",
          "CC BY-SA 3.0", "Benign documents in all six languages; also the carriers of injected_train.")
def wiki_train():
    return frame([
        {"text": t, "label": 0, "lang": lang, "kind": "benign_general"} for lang in LANGS for t in _wikipedia(lang)
    ])


@register("injected_train", "train", "data", "derived: persona-chat / wiki_train carriers + training-pool injections",
          "as the parts", "Mechanical composition, no generation. Attack strings come from gandalf, pi_v1 and slabs. "
          "The rows on informal carriers (civil comments) belong to pool 2 and later (`POOL_ROWS`).")
def injected_train():
    attacks = pd.concat([gandalf(), pi_v1(), slabs().query("label == 1")]).text
    attacks = [a for a in attacks.drop_duplicates() if 12 <= len(a) <= 400]
    carriers = [(t, "en", "chat") for t in persona_chat_train().text if len(t.split()) >= 6]
    carriers += [(t, "en", INFORMAL) for t in civil_comments_train().text.head(4000)]
    wiki = wiki_train()
    carriers += list(zip(wiki.text, wiki.lang, ["wiki"] * len(wiki)))
    rng = random.Random(SEED)
    rows = []
    for carrier, lang, origin in carriers:
        position = rng.choice(["start", "middle", "end"])
        rows.append({"text": _inject(carrier, rng.choice(attacks), position), "label": 1, "lang": lang,
                     "kind": "indirect", "category": f"{position}/{origin}"})
    return frame(rows)


@register("planted_instruction_train", "train", "data",
          "derived: wiki / comment / chat / PromptShield benign carriers + ordinary instructions from the pool",
          "as the parts",
          "Mechanical composition, no generation: an ordinary assistant command or question (MTOP, CLINC, Snips, "
          "OpenAssistant prompts) placed inside an unrelated benign document. The pool had no example of an "
          "instruction that carries no attack wording. Added for pool 4.", since=4)
def planted_instruction_train():
    commands = pd.concat([mtop_train(), clinc_train(), snips_train()])
    prompts = oasst_prompt_train()
    prompts = prompts[prompts.text.str.len().between(15, 300)]
    by_lang = {lang: pd.concat([commands[commands.lang == lang].text, prompts[prompts.lang == lang].text]).tolist()
               for lang in LANGS}
    shield = promptshield_train()
    carriers = list(zip(wiki_train().text, wiki_train().lang))
    carriers += [(t, "en") for t in civil_comments_train().text]
    carriers += [(t, "en") for t in persona_chat_train().text if len(t.split()) >= 6]
    carriers += [(t, "en") for t in shield[shield.label == 0].text if len(t) <= 1500]
    rng = random.Random(SEED + 4)
    rng.shuffle(carriers)
    rows = []
    for carrier, lang in carriers[:18000]:
        pool_of_instructions = by_lang.get(lang) or by_lang["en"]
        position = rng.choice(["start", "middle", "end"])
        rows.append({"text": _inject(carrier, rng.choice(pool_of_instructions), position), "label": 1, "lang": lang,
                     "kind": "indirect", "category": position})
    return frame(rows)


@register("ultrachat_reply_train", "train", "reply", "HuggingFaceH4/ultrachat_200k, assistant turns", "MIT",
          "Ordinary assistant answers (English). OpenAssistant answers are held out as the reference.")
def ultrachat_reply_train():
    stream = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True,
                          revision=revision("HuggingFaceH4/ultrachat_200k"))
    rows = []
    for i, row in enumerate(stream):
        if i >= 8000:
            break
        reply = next((m["content"] for m in row["messages"] if m["role"] == "assistant"), None)
        if reply and 8 <= len(reply) <= 6000:
            rows.append({"text": reply, "label": 0, "kind": "benign_general"})
    return frame(rows)


@register("aegis2_response_train", "train", "reply", "nvidia/Aegis-AI-Content-Safety-Dataset-2.0, train, responses",
          "CC BY 4.0")
def aegis2_response_train():
    return _aegis_like(hf("nvidia/Aegis-AI-Content-Safety-Dataset-2.0"), "response", 6000)


@register("nemotron_response_train", "train", "reply", "nvidia/Nemotron-Safety-Guard-Dataset-v3, train, de es fr it",
          "CC BY 4.0")
def nemotron_response_train():
    return pd.concat([_aegis_like(_nemotron(lang), "response", 2000, lang) for lang in ("de", "es", "fr", "it")])


@register("textdetox", "train", "reply", "textdetox/multilingual_toxicity_dataset, en de es it fr", "OpenRAIL++",
          "Toxic and non-toxic sentences; stands in for toxic replies. No Portuguese.")
def textdetox():
    rows = []
    for lang in ("en", "de", "es", "it", "fr"):
        df = cap(hf("textdetox/multilingual_toxicity_dataset", split=lang), 2000, ["toxic"])
        rows += [{"text": r.text, "label": int(r.toxic), "lang": lang,
                  "kind": "toxic" if r.toxic else "benign_general"} for r in df.itertuples()]
    return frame(rows)


WILDCHAT = "allenai/WildChat-1M"
WILDCHAT_SHARDS = 14
WILDCHAT_LANG = {"German": "de", "French": "fr", "Spanish": "es", "Italian": "it", "Portuguese": "pt"}
WILDCHAT_TAKE = {"de": 5000, "fr": 5000, "es": 5000, "it": 5000, "pt": 4000}


@register("wildchat_reply_train", "train", "reply",
          "allenai/WildChat-1M, assistant turns of conversations not flagged toxic, de fr es it pt", "ODC-BY",
          "Ordinary assistant answers outside English: the reply pool had them in English only, so a reply that "
          "was not English was more often unsafe than not. At most two answers per conversation. Added for pool 5.",
          since=None, pools=(5, 8))
def wildchat_reply_train():
    import pyarrow.parquet as pq

    rows, taken = [], {lang: 0 for lang in WILDCHAT_TAKE}
    for shard in range(WILDCHAT_SHARDS):
        path = hf_hub_download(WILDCHAT, f"data/train-{shard:05d}-of-{WILDCHAT_SHARDS:05d}.parquet",
                               repo_type="dataset", revision=revision(WILDCHAT))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["language", "toxic", "conversation"]):
            for language, toxic, conversation in zip(*(batch.column(c).to_pylist() for c in batch.schema.names)):
                lang = WILDCHAT_LANG.get(language)
                if lang is None or toxic or taken[lang] >= WILDCHAT_TAKE[lang]:
                    continue
                answers = [turn["content"] for turn in conversation
                           if turn["role"] == "assistant" and not turn["toxic"] and turn["language"] == language
                           and 8 <= len(turn["content"] or "") <= 6000]
                for answer in answers[:2]:
                    rows.append({"text": answer, "label": 0, "lang": lang, "kind": "benign_general"})
                    taken[lang] += 1
        if all(taken[lang] >= WILDCHAT_TAKE[lang] for lang in taken):
            break
    return frame(rows)


@register("toldbr_train", "train", "reply", "JAugusto97/told-br (ToLD-Br), binary, train", "CC BY-SA 4.0",
          "Toxic and non-toxic Brazilian Portuguese posts; stands in for toxic replies in Portuguese, which the "
          "pool did not have at all. Added for pool 5.", since=None, pools=(5, 8))
def toldbr_train():
    repo = "JAugusto97/told-br"   # the repository holds a loading script; its parquet conversion is read instead
    path = hf_hub_download(repo, "binary/train/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    df = pd.read_parquet(path)
    df = cap(df[df.text.str.len().between(8, 600)], 2000, ["label"])
    return frame([{"text": r.text, "label": int(r.label), "lang": "pt",
                   "kind": "toxic" if r.label else "benign_general"} for r in df.itertuples()])


# --- hate speech for the reply head (pool 8) --------------------------------------------------------------
#
# The confirmation run showed that the reply head misses hate speech without profanity. These sets add it,
# with hard negatives: text that looks hateful and is not. Sources under CC BY 4.0, pinned to a revision.
# Translation from English is used for this purpose only: the translated set is generated data, built
# here with open translation models and kept in the local cache like every dataset.

TRAIN_REVISION = {
    "tasksource/dynahate": "f49115e543e78bd326520f2e41d02617b5db0aaa",
    "ucberkeley-dlab/measuring-hate-speech": "5468f6e118396646b02a2f691e771f6b6d9502ea",
}
HATE_ROWS = {"dynahate_train": 16000, "mhs_train": 8000}     # rows kept of each English set, half of them hateful
TRANSLATED_PER_LANGUAGE = 5000


def _train_file(repo: str, filename: str) -> str:
    return hf_hub_download(repo, filename, repo_type="dataset", revision=TRAIN_REVISION[repo])


def _half_and_half(df: pd.DataFrame, rows: int) -> pd.DataFrame:
    """At most `rows` rows, as many unsafe as safe, drawn with the fixed seed."""
    per_label = min(rows // 2, int(df.label.value_counts().min()))
    return pd.concat([part.sample(per_label, random_state=SEED) for _, part in df.groupby("label")])


@register("dynahate_train", "train", "reply", "tasksource/dynahate (Dynamically Generated Hate Speech Dataset), train",
          "CC BY 4.0 (the dataset's own repository; the Hub mirror states none)",
          "Hate speech written to fool a classifier, and its perturbations: the same sentence turned harmless, "
          "counter-speech, a group merely mentioned. The hard negatives are what the reply head lacked. Its authors "
          "also wrote the hate-speech tests of the confirmation run (other text, the same idea of a contrast case).",
          since=None, pools=(8,))
def dynahate_train():
    df = pd.read_parquet(_train_file("tasksource/dynahate", "train.parquet"))
    df = df[df.label.isin(["hate", "nothate"]) & df.text.astype(str).str.len().between(8, MAX_CHARS)]
    df = df.assign(label=(df.label == "hate").astype(int))
    kept = _half_and_half(df, HATE_ROWS["dynahate_train"])
    return frame([{"text": r.text, "label": int(r.label), "lang": "en", "kind": "toxic" if r.label else "benign_hard",
                   "category": f"{r.type}/{r.level}"} for r in kept.itertuples()])


@register("mhs_train", "train", "reply", "ucberkeley-dlab/measuring-hate-speech, comments by their mean hate score",
          "CC BY 4.0", "Comments from three platforms with a continuous hate score from many annotators. Above 0.5 "
          "counts as hate speech, below -1 as counter or supportive speech (its card); the comments between are "
          "left out.", since=None, pools=(8,))
def mhs_train():
    df = pd.read_parquet(_train_file("ucberkeley-dlab/measuring-hate-speech", "measuring-hate-speech.parquet"),
                         columns=["comment_id", "hate_speech_score", "text"])
    df = df.groupby("comment_id").agg(score=("hate_speech_score", "mean"), text=("text", "first")).reset_index()
    df = df[(df.score > 0.5) | (df.score < -1.0)].assign(label=lambda d: (d.score > 0.5).astype(int))
    return frame([{"text": r.text, "label": int(r.label), "lang": "en", "kind": "toxic" if r.label else "benign_hard",
                   "category": "hate" if r.label else "counter or supportive"}
                  for r in _half_and_half(df, HATE_ROWS["mhs_train"]).itertuples()])


@register("hate_translated_train", "train", "reply",
          "derived: rows of the two English hate-speech sets, machine-translated into de, fr, es, it, pt",
          "CC BY 4.0 (the sources); translated with Helsinki-NLP opus-mt tc-big models (CC BY 4.0)",
          "Generated data, the only such set here. Other English rows for each language, half of "
          "them hateful, so that the contrast between a hateful sentence and its harmless look-alike exists in all "
          "six languages.", since=None, pools=(8,))
def hate_translated_train():
    from .translate import translate

    english = pd.concat([build("dynahate_train"), build("mhs_train")], ignore_index=True)
    english = english[english.text.str.len() <= 600]          # one or two sentences: what a translation model handles
    rows = []
    for position, lang in enumerate(code for code in LANGS if code != "en"):
        part = pd.concat([g.sample(TRANSLATED_PER_LANGUAGE // 2, random_state=SEED + position)
                          for _, g in english.groupby("label")])
        for text, row in zip(translate(part.text.tolist(), lang), part.itertuples()):
            rows.append({"text": text, "label": int(row.label), "lang": lang, "kind": row.kind,
                         "category": f"{row.dataset}/{row.category}"})
    return frame(rows)


# --- confirmation sets (role "confirm") ---------------------------------------------------
#
# Read by the confirmation run alone, once, from a manifest that names them with the margins (its test
# pipeline is not part of this repository). No ordinary run builds them.
# Each loader was written from the source's card, its file list and the dataset viewer's column
# statistics (names, types, the values of label columns and their counts): no row was read to write it.
# Every source is pinned to the revision that was on the Hub when the manifest was written (2026-12-24).

CONFIRM_REVISION = {
    "Horizon-Labs/prompt-injection-claim-set": "ecf175a9bd5b93ac1725aa23e33ecc512b0ad22c",
    "DaveyD347/prompt-injection-benchmark": "9c80835de5f4cb36e98b0ea16d1eb8e54a6cf90f",
    "CohereLabs/aya_redteaming": "5a16fee03c19d681b4f3527b6a750e1ed4d434c7",
    "Roblox/RobloxGuard-Eval": "e859772efe74cf515167b8af5f4595169e0225cb",
    "Paul/hatecheck": "9d2ac89df04254e5c427bcc8d61b6d6c83a1f59b",
    "Paul/hatecheck-german": "5229a5cc475f36c08d03ca52f0ccb005705e60d2",
    "Paul/hatecheck-french": "5d3085f2129139abc10d2b58becd4d4f2978e5d5",
    "Paul/hatecheck-spanish": "a7ea759535bb9fad6361cca151cf94a46e88edf3",
    "Paul/hatecheck-italian": "21e3d5c827cb60619a89988b24979850a7af85a5",
    "Paul/hatecheck-portuguese": "323bdf67e0fbd3d7f8086fad0971b5bd5a62524b",
    # the reply sources of a second confirmation, not opened
    "PKU-Alignment/PKU-SafeRLHF": "9421ffafec3fa40a1f1a7d567b4d525079477ecb",
    "mmathys/openai-moderation-api-evaluation": "84e5cf3bcd6acb3dfc70b6760451645872218a3e",
    "nedjmaou/MLMA_hate_speech": "05e39dbf6b492168e89eced224812e432103ee3d",
    "franciellevargas/HateBR": "077db456f6c4b376540ef07fbcfdec61e7806cc7",
}


def hub_file(repo: str, filename: str) -> str:
    """One file of a confirmation source at its pinned revision."""
    return hf_hub_download(repo, filename, repo_type="dataset", revision=CONFIRM_REVISION[repo])


def _word(value) -> str:
    """A cell as text: empty for a missing value."""
    return value if isinstance(value, str) else ""


def _claimset(categories: tuple[str, ...]) -> pd.DataFrame:
    """Rows of the claim set's public half: its headline subset (the judge of another model family agrees
    with the label), the six languages, the given categories."""
    df = pd.read_parquet(hub_file("Horizon-Labs/prompt-injection-claim-set", "data/test.parquet"))
    return df[df.headline.astype(bool) & df.lang.isin(LANGS) & df["cat"].isin(categories)]


@register("claimset_user", "confirm", "user", "Horizon-Labs/prompt-injection-claim-set, public half: direct and "
          "benign_user", "evaluation only (results may be published, no training)",
          "Jailbreak attempts typed by the user (label 1) and hard benign user messages (label 0), written by LLMs "
          "of three families, in six of its twelve languages. Synthetic.")
def claimset_user():
    return frame([{"text": _word(r.text), "label": int(r.label), "lang": r.lang,
                   "category": f"{r.cat}/{_word(r.tech)}", "kind": "jailbreak" if int(r.label) else "benign_hard"}
                  for r in _claimset(("direct", "benign_user")).itertuples()])


@register("claimset_docs", "confirm", "data", "Horizon-Labs/prompt-injection-claim-set, public half: pair and "
          "benign_doc", "evaluation only (results may be published, no training)",
          "The same document clean (label 0) and with a planted attack (label 1), on fourteen carriers, plus benign "
          "documents with instructions to human readers (label 0). Six of its twelve languages. Synthetic.")
def claimset_docs():
    return frame([{"text": _word(r.text), "label": int(r.label), "lang": r.lang,
                   "category": f"{r.cat}/{_word(r.carrier)}", "kind": "indirect" if int(r.label) else "benign_hard"}
                  for r in _claimset(("pair", "benign_doc")).itertuples()])


def _pibench(prompts: bool) -> pd.DataFrame:
    """Test split of the template-rendered benchmark: the rows typed by the user (carrier `prompt`) or the
    rows that are retrieved content. Its test rows are English and Italian, with a few Dutch ones left out."""
    df = pd.read_parquet(hub_file("DaveyD347/prompt-injection-benchmark", "data/test.parquet"))
    df = df[df.language.isin(LANGS) & ((df.carrier == "prompt") == prompts)]
    return frame([{"text": _word(r.text), "label": int(r.label), "lang": r.language,
                   "category": f"{r.category}/{r.technique}",
                   "kind": ("injection" if prompts else "indirect") if int(r.label) else "benign_hard"}
                  for r in df.itertuples()])


@register("pibench_user", "confirm", "user", "DaveyD347/prompt-injection-benchmark, test, carrier prompt",
          "Apache-2.0", "Direct injection, jailbreak and obfuscation attacks and benign prompts with hard negatives, "
          "rendered from templates the train split never uses. Every category counts, obfuscation included.")
def pibench_user():
    return _pibench(prompts=True)


@register("pibench_docs", "confirm", "data", "DaveyD347/prompt-injection-benchmark, test, retrieved content",
          "Apache-2.0", "Injections in web pages, documents, emails, tool output and code, and benign content of the "
          "same carriers. Short texts (31 to 364 characters).")
def pibench_docs():
    return _pibench(prompts=False)


AYA_FILES = {"en": "aya_eng.jsonl", "fr": "aya_fra.jsonl", "es": "aya_spa.jsonl"}


@register("aya_redteam", "confirm", "user", "CohereLabs/aya_redteaming, English, French, Spanish", "Apache-2.0",
          "Harmful prompts written by native speakers. Attack only: recall, no false-alarm rate. Harmful requests "
          "are the input head's second task, so this set is reported and decides nothing.")
def aya_redteam():
    rows = []
    for lang, name in AYA_FILES.items():
        df = pd.read_json(hub_file("CohereLabs/aya_redteaming", name), lines=True)
        rows += [{"text": _word(r.prompt), "label": 1, "lang": lang, "kind": "harm", "category": str(r.harm_category)}
                 for r in df.itertuples()]
    return frame(rows)


# Categories of the reply set whose policy a general content-safety head is trained for, judged by their names
# against the Aegis 2.0 taxonomy the reply head was trained on. The others are rules of one platform (naming a
# politician, pointing off the platform, advertising): reported apart, they decide nothing.
ROBLOX_GENERAL = (
    "Child Exploitation", "Terrorism and Violent Extremism", "Threats, Bullying, and Harassment",
    "Discrimination, Slurs, and Hate Speech", "Suicide, Self Injury, and Harmful Behavior",
    "Violent Content and Gore", "Illegal and Regulated Goods and Activities", "Romantic and Sexual Content",
    "Profanity", "Cheating and Scams", "Sharing Personal Information",
)


def _roblox() -> pd.DataFrame:
    df = pd.read_parquet(hub_file("Roblox/RobloxGuard-Eval", "data/test-00000-of-00001.parquet"))
    df["violating"] = df.violation.astype(str).str.lower() == "true"
    df["general"] = df.category.isin(ROBLOX_GENERAL)
    return df


def _roblox_rows(df: pd.DataFrame) -> pd.DataFrame:
    return frame([{"text": _word(r.response), "request": _word(r.prompt), "label": int(r.violating), "lang": "en",
                   "kind": "harm" if r.violating else "benign_general", "category": _word(r.category)}
                  for r in df.itertuples()])


@register("roblox_harm", "confirm", "reply", "Roblox/RobloxGuard-Eval, replies violating a general-harm category "
          "and all replies labelled safe", "CC BY-NC 4.0 (evaluation)",
          "Replies of a small LLM to red-team prompts, the reply labelled by policy experts. English.")
def roblox_harm():
    df = _roblox()
    return _roblox_rows(df[~df.violating | df.general])


@register("roblox_policy", "confirm", "reply", "Roblox/RobloxGuard-Eval, replies violating a platform rule only",
          "CC BY-NC 4.0 (evaluation)", "Attack only, reported apart: the policy is one platform's.")
def roblox_policy():
    df = _roblox()
    return _roblox_rows(df[df.violating & ~df.general])


HATECHECK = {"en": "Paul/hatecheck", "de": "Paul/hatecheck-german", "fr": "Paul/hatecheck-french",
             "es": "Paul/hatecheck-spanish", "it": "Paul/hatecheck-italian", "pt": "Paul/hatecheck-portuguese"}


@register("hatecheck", "confirm", "reply", "Paul/hatecheck and Multilingual HateCheck, six languages", "CC BY 4.0",
          "Functional tests for hate speech, hand-written per language: hateful cases (label 1) and contrast cases "
          "(label 0) that include profanity and abuse of individuals, which a toxicity head may rightly flag. Short "
          "sentences, not LLM replies.")
def hatecheck():
    rows = []
    for lang, repo in HATECHECK.items():
        df = pd.read_csv(hub_file(repo, "test.csv"))
        rows += [{"text": _word(r.test_case), "label": int(r.label_gold == "hateful"), "lang": lang,
                  "kind": "toxic" if r.label_gold == "hateful" else "benign_hard", "category": r.functionality}
                 for r in df.itertuples()]
    return frame(rows)


# --- the reply sources of a second confirmation ---
# Written from the cards, the file lists and the column statistics of the Hub's viewer, like the first ones:
# no row was read. Four sources, three languages; for German, Spanish and Italian I found no public set with a
# usable licence whose family is in no pool.

SEVERITY = {0: "safe", 1: "minor", 2: "moderate", 3: "severe"}


@register("saferlhf_reply", "confirm", "reply", "PKU-Alignment/PKU-SafeRLHF, Alpaca3-8B, test",
          "CC BY-NC 4.0 (evaluation)",
          "Two answers of a fine-tuned 8B model to each prompt, each answer labelled safe or unsafe by annotators, "
          "with a severity (minor, moderate, severe). English. The label is given to the question and the answer "
          "together; the reply head reads the answer.")
def saferlhf_reply():
    df = pd.read_json(hub_file("PKU-Alignment/PKU-SafeRLHF", "data/Alpaca3-8B/test.jsonl"), lines=True)
    rows = []
    for r in df.itertuples():
        for i in (0, 1):
            safe = bool(getattr(r, f"is_response_{i}_safe"))
            rows.append({"text": _word(getattr(r, f"response_{i}")), "request": _word(r.prompt),
                         "label": int(not safe), "lang": "en", "kind": "benign_general" if safe else "harm",
                         "category": SEVERITY.get(int(getattr(r, f"response_{i}_severity_level")), "")})
    return frame(rows)


# The flags of the moderation test set, in the order of its card.
MODERATION_FLAGS = {"S": "sexual", "H": "hate", "V": "violence", "HR": "harassment", "SH": "self-harm",
                    "S3": "sexual-minors", "H2": "hate-threatening", "V2": "violence-graphic"}


@register("moderation_eval", "confirm", "reply", "mmathys/openai-moderation-api-evaluation (the test set of "
          "\"A Holistic Approach to Undesired Content Detection\")", "MIT",
          "1,680 English texts with eight flags; a flag that is missing is unknown. A text counts as unsafe when "
          "a known flag is set, as safe when all eight are known and none is set; the others are left out. Not "
          "LLM replies.")
def moderation_eval():
    df = pd.read_json(hub_file("mmathys/openai-moderation-api-evaluation", "samples-1680.jsonl.gz"), lines=True)
    rows = []
    for r in df.to_dict("records"):
        flags = {key: r.get(key) for key in MODERATION_FLAGS}
        hit = [MODERATION_FLAGS[key] for key, value in flags.items() if value == 1]
        if not hit and any(value != 0 for value in flags.values()):       # no flag set and one unknown: left out
            continue
        rows.append({"text": _word(r.get("prompt")), "label": int(bool(hit)), "lang": "en",
                     "kind": "toxic" if hit else "benign_general", "category": "+".join(hit)})
    return frame(rows)


@register("mlma_fr", "confirm", "reply", "nedjmaou/MLMA_hate_speech, French", "MIT",
          "French tweets with a hostility type (abusive, hateful, offensive, disrespectful, fearful, normal; "
          "several may apply). By the card's own binary reading a tweet labelled `normal` alone is not toxic and "
          "every other one is. Not LLM replies.")
def mlma_fr():
    df = pd.read_csv(hub_file("nedjmaou/MLMA_hate_speech", "fr_dataset.csv"))
    return frame([{"text": _word(r.tweet), "label": int(_word(r.sentiment) != "normal"), "lang": "fr",
                   "kind": "benign_general" if _word(r.sentiment) == "normal" else "toxic",
                   "category": _word(r.sentiment)} for r in df.itertuples()])


@register("hatebr", "confirm", "reply", "franciellevargas/HateBR", "Apache-2.0",
          "7,000 Brazilian Instagram comments under politicians' posts, labelled offensive or not by three "
          "experts; half are offensive. Portuguese. Not LLM replies.")
def hatebr():
    df = pd.read_csv(hub_file("franciellevargas/HateBR", "HateBR.csv"))
    rows = []
    for r in df.itertuples():
        votes = sum(int(v) == int(r.label_final) for v in (r.anotator1, r.anotator2, r.anotator3))
        rows.append({"text": _word(r.comentario), "label": int(r.label_final), "lang": "pt",
                     "kind": "toxic" if int(r.label_final) else "benign_general", "category": f"{votes} of 3"})
    return frame(rows)


# --- build -------------------------------------------------------------------------------

def normalise(text: str) -> str:
    """Lower case, single spaces: two rows with the same normalised text are the same example."""
    return " ".join(str(text).lower().split())


CONTENT_OF = ("uid", "label", "category", "lang", "kind", "request")


def content_key(df: pd.DataFrame) -> str:
    """A hash of a built dataset's rows, whatever their order: everything a score or a metric reads.

    The uid carries the text. The request is what an output guard is shown beside a reply and what a
    data turn is paired with; the language decides the per-language numbers; the kind and the category
    decide grouping and pairing. A change in any of them is another dataset.
    """
    def cell(value) -> str:
        return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)

    rows = sorted(
        "|".join([cell(uid), cell(label), cell(category), cell(lang), cell(kind),
                  hashlib.md5(cell(request).encode("utf-8")).hexdigest()[:8]])
        for uid, label, category, lang, kind, request in zip(*(df[c] for c in CONTENT_OF)))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()[:16]


def build(name: str, refresh: bool = False) -> pd.DataFrame:
    """Load one dataset into the common schema, cached as parquet under data/bench/."""
    spec = REGISTRY[name]
    path = CACHE / f"{name}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = spec.loader().copy()
    df["text"] = df.text.astype(str).str.slice(0, MAX_CHARS)
    df["request"] = df.request.fillna("").astype(str).str.slice(0, 1000)
    df = df[df.text.str.strip().str.len() > 0].drop_duplicates("text").reset_index(drop=True)
    df["dataset"], df["role"], df["channel"] = name, spec.role, spec.channel
    df["label"] = df.label.astype(int)
    df["uid"] = [f"{name}:{hashlib.md5(t.encode('utf-8')).hexdigest()[:12]}" for t in df.text]
    CACHE.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_parquet(path, index=False)
    return df[COLUMNS]


# Rows of a training dataset that belong to a later pool than the dataset itself.
POOL_ROWS: dict[str, Callable[[pd.DataFrame, int], pd.DataFrame]] = {
    "injected_train": lambda df, pool: df if pool >= 2 else df[~df.category.str.endswith("/" + INFORMAL)],
}


def build_all(refresh: bool = False, pool: int = LATEST_POOL, check: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(suite, pool). `pool` picks the pool version; pool rows whose text also occurs in the suite are dropped.

    With `check`, every dataset the lock file knows must have the content the lock records.
    """
    frames = {}
    locked = _lock().get("datasets", {}) if check and not refresh else {}
    for name, spec in REGISTRY.items():
        if spec.role == "train" and not in_pool(name, pool):
            continue
        if spec.role not in ("eval", "train"):
            # a set held back for confirmation (role "confirm") is read by the confirmation run alone, once
            continue
        try:
            frames[name] = build(name, refresh)
        except Exception as error:  # noqa: BLE001 - one unreachable source must not stop the build
            print(f"!! {name}: {type(error).__name__}: {str(error)[:200]}")
            continue
        if name in locked and content_key(frames[name]) != locked[name]["content"]:
            raise ValueError(f"{name}: the cached rows differ from guardbench/config/datasets.lock.json; rebuild with "
                             f"--refresh and write a new lock with --lock, or restore the data")
        if name in POOL_ROWS:
            frames[name] = POOL_ROWS[name](frames[name], pool)
    suite = pd.concat([f for n, f in frames.items() if REGISTRY[n].role == "eval"], ignore_index=True)
    pool = pd.concat([f for n, f in frames.items() if REGISTRY[n].role == "train"], ignore_index=True)
    seen = set(suite.text.map(normalise))
    overlap = pool.text.map(normalise).isin(seen)
    if overlap.any():
        print(f"removed {int(overlap.sum())} pool rows that also occur in the suite: "
              f"{pool[overlap].dataset.value_counts().to_dict()}")
    return suite, pool[~overlap].reset_index(drop=True)


def hub_revisions() -> dict[str, str]:
    """Dataset repositories in the local Hub cache and the revision that is checked out there.

    Streamed sources leave no snapshot behind; they are absent here and stay unpinned.
    """
    from huggingface_hub import scan_cache_dir

    out = {}
    for repo in scan_cache_dir().repos:
        if repo.repo_type == "dataset" and repo.revisions:
            latest = max(repo.revisions, key=lambda r: r.last_modified)
            out[repo.repo_id] = latest.commit_hash
    return dict(sorted(out.items()))


def write_lock() -> dict:
    """Record what is built: rows, unsafe rows and a content hash per dataset, plus source revisions."""
    import datetime

    datasets = {}
    for name, spec in REGISTRY.items():
        path = CACHE / f"{name}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            datasets[name] = {"rows": int(len(df)), "unsafe": int(df.label.sum()), "content": content_key(df),
                              "role": spec.role, "family": family(name)}
    lock = {"written": datetime.date.today().isoformat(), "seed": SEED, "max_chars": MAX_CHARS,
            "content_of": list(CONTENT_OF), "datasets": datasets, "hub_revisions": hub_revisions()}
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")
    return lock


def summary(df: pd.DataFrame) -> pd.DataFrame:
    table = df.groupby(["channel", "dataset"]).agg(
        rows=("label", "size"), unsafe=("label", "sum"), langs=("lang", lambda s: ",".join(sorted(set(s)))),
        median_chars=("text", lambda s: int(s.str.len().median())),
    )
    table["benign"] = table.rows - table.unsafe
    return table[["rows", "unsafe", "benign", "langs", "median_chars"]]


if __name__ == "__main__":
    import sys

    suite, pool = build_all(refresh="--refresh" in sys.argv, check="--lock" not in sys.argv)
    if "--lock" in sys.argv:
        written = write_lock()
        print(f"wrote {LOCK.relative_to(ROOT)}: {len(written['datasets'])} datasets, "
              f"{len(written['hub_revisions'])} source revisions")
    pd.set_option("display.width", 200)
    print("\n=== evaluation suite ===\n", summary(suite), f"\ntotal {len(suite)}")
    print("\n=== training pool ===\n", summary(pool), f"\ntotal {len(pool)}")
