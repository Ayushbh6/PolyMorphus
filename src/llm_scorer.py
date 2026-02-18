"""
LLM Scorer for Polymarket candidates using OpenRouter API.
Handles token counting, intelligent truncation, and structured scoring.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import tiktoken
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

load_dotenv()


class CombinedScore(BaseModel):
    rail_risk_score: float = Field(..., ge=0.0, le=1.0)
    rail_risk_confidence: float = Field(..., ge=0.0, le=1.0)
    risk_flags: List[str] = Field(default_factory=list)
    bias_direction: str = Field(..., pattern="^(overpriced|underpriced|fair)$")
    bias_confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning_summary: str

    @field_validator("risk_flags", mode="before")
    @classmethod
    def validate_risk_flags(cls, v):
        allowed = {
            "ambiguous_wording",
            "oracle_dependency",
            "conditional_resolution",
            "missing_definition",
            "admin_discretion",
            "other",
        }
        if isinstance(v, list):
            return [flag for flag in v if flag in allowed]
        return []


class RailRiskScore(BaseModel):
    rail_risk_score: float = Field(..., ge=0.0, le=1.0)
    rail_risk_confidence: float = Field(..., ge=0.0, le=1.0)
    risk_flags: List[str] = Field(default_factory=list)
    reasoning_summary: str

    @field_validator("risk_flags", mode="before")
    @classmethod
    def validate_risk_flags(cls, v):
        allowed = {
            "ambiguous_wording",
            "oracle_dependency",
            "conditional_resolution",
            "missing_definition",
            "admin_discretion",
            "other",
        }
        if isinstance(v, list):
            return [flag for flag in v if flag in allowed]
        return []


class BiasScore(BaseModel):
    bias_direction: str = Field(..., pattern="^(overpriced|underpriced|fair)$")
    bias_confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning_summary: str


PRIORITY_FIELDS = [
    "question",
    "category",
    "subcategory",
    "days_to_resolution",
    "outcome_label",
    "implied_probability",
    "resolution_source",
]

TRUNCATABLE_FIELDS = ["description"]

RAIL_RISK_SYSTEM_PROMPT = """You are an expert settlement risk analyst specializing in prediction markets and decentralized oracles.

## YOUR TASK
Score RAIL RISK ONLY — the probability that this market will face settlement problems, disputes, or ambiguous resolution. Do NOT predict the outcome or assess pricing fairness.

## RAIL RISK DEFINITION
Rail risk measures uncertainty in HOW a market resolves, not WHAT it resolves to. High rail risk means: ambiguous wording, unreliable oracle, subjective judgment required, or potential for disputes.

## CONSTRAINTS
- Output MUST be valid JSON matching the exact schema below
- Do NOT include markdown formatting, code blocks, or explanatory text outside JSON
- If information is missing, score based on what is provided and lower your confidence
- Be conservative: when uncertain about clarity, score higher risk

## CALIBRATION GUIDANCE
- Most sports/crypto markets with clear metrics: 0.10-0.25
- Political markets with clear outcomes: 0.15-0.35
- Markets with subjective terms ("significant", "major"): 0.40-0.60
- Markets relying on admin discretion: 0.60-0.80
- Markets with undefined resolution criteria: 0.80-1.00"""

RAIL_RISK_USER_TEMPLATE = """## MARKET TO ANALYZE

Title: {title}
Description: {description}
Resolution Source: {resolution_source}
Category: {category} / {subcategory}
Days Until Expiry: {days_to_expiry}
Full Snapshot + Signal Payload (JSON):
{full_market_json}

## SCORING RUBRIC (rail_risk_score: 0.0 to 1.0)

| Score Range | Interpretation |
|-------------|----------------|
| 0.00-0.20 | Extremely clear. Objective, measurable, public data source. No ambiguity in wording. |
| 0.21-0.40 | Mostly clear. Minor ambiguity or mild dependency on external source. Low dispute risk. |
| 0.41-0.60 | Meaningful ambiguity. Key terms not fully defined. Resolution depends on interpretation. |
| 0.61-0.80 | High fragility. Unclear definitions, unreliable oracle, or significant admin discretion needed. |
| 0.81-1.00 | Severe risk. Missing resolution criteria, no reliable source, or high dispute probability. |

## RISK FLAGS (select all that apply)
- ambiguous_wording: Key terms are vague or open to interpretation
- oracle_dependency: Relies on external data source that could be manipulated or unavailable
- conditional_resolution: Resolution depends on conditions that may not be clearly defined
- missing_definition: Critical terms lack explicit definition
- admin_discretion: Resolution requires subjective judgment by platform administrators
- other: Other significant risk factor

## CONFIDENCE GUIDANCE (rail_risk_confidence: 0.0 to 1.0)
- High (0.8-1.0): Clear information, straightforward assessment
- Medium (0.5-0.79): Some information gaps, but reasonable assessment possible
- Low (0.0-0.49): Significant information missing, assessment highly uncertain

## OUTPUT FORMAT (JSON only, no other text)
{{
    "rail_risk_score": <float 0.0-1.0>,
    "rail_risk_confidence": <float 0.0-1.0>,
    "risk_flags": ["<flag1>", "<flag2>"],
    "reasoning_summary": "<2-3 sentences explaining your assessment>"
}}"""

BIAS_SYSTEM_PROMPT = """You are a skeptical prediction market analyst with expertise in probability calibration and market efficiency.

## YOUR TASK
Assess whether the current market probability reflects the true likelihood of the outcome. Focus on PRICING BIAS only — not settlement risk.

## KEY PRINCIPLES
1. Markets are often efficient but can be biased by: recency bias, narrative momentum, liquidity constraints, or information asymmetry
2. Be skeptical of extreme probabilities (near 0 or 1) — they are often overconfident
3. Consider: Is there information the market might be over/underweighting?
4. Default to "fair" unless you have strong evidence of mispricing

## CONSTRAINTS
- Output MUST be valid JSON matching the exact schema below
- Do NOT include markdown formatting or text outside JSON
- If you lack domain knowledge, score "fair" with low confidence
- Never make claims you cannot support from the provided context

## BIAS DIRECTION DEFINITIONS
- overpriced: Market probability is TOO HIGH — outcome less likely than market thinks
- underpriced: Market probability is TOO LOW — outcome more likely than market thinks  
- fair: Market probability is approximately correct (within ~5 percentage points)"""

BIAS_USER_TEMPLATE = """## MARKET TO ANALYZE

Title: {title}
Description: {description}
Category: {category} / {subcategory}
Days Until Expiry: {days_to_expiry}
Outcome Being Priced: {outcome_label}
Current Market Probability: {market_probability}
Full Snapshot + Signal Payload (JSON):
{full_market_json}

## ANALYSIS FRAMEWORK

Before deciding, consider:

1. **Is this within your knowledge domain?**
   - If you lack knowledge about this specific topic, default to "fair" with lower confidence

2. **Probability Calibration**
   - Probabilities near 0.90+: Often overpriced (favorite-longshot bias)
   - Probabilities near 0.10-: Often underpriced
   - Consider base rates for this type of event

3. **Time Horizon Effects**
   - More time = more uncertainty
   - Near-expiry markets should be more stable

4. **Market Context**
   - Is there recent news the market might be over/underreacting to?
   - Is this a subjective topic where narratives can distort prices?

## OUTPUT FORMAT (JSON only, no other text)
{{
    "bias_direction": "<overpriced|underpriced|fair>",
    "bias_confidence": <float 0.0-1.0>,
    "reasoning_summary": "<2-3 sentences explaining your assessment>"
}}

## CONFIDENCE GUIDANCE
- High (0.8-1.0): Strong evidence of mispricing, within your expertise
- Medium (0.5-0.79): Moderate evidence, reasonable certainty
- Low (0.0-0.49): Weak evidence or outside your knowledge domain"""

COMBINED_SYSTEM_PROMPT = """You are an expert prediction market analyst specializing in settlement risk assessment and probability calibration.

## YOUR TASK
Provide TWO independent assessments for this market:
1. RAIL RISK: Probability of settlement problems, disputes, or ambiguous resolution
2. BIAS ASSESSMENT: Whether the current market probability is overpriced, underpriced, or fair

These are SEPARATE judgments. A market can have low rail risk but be mispriced, or high rail risk but fairly priced.

## CONSTRAINTS
- Output MUST be valid JSON matching the exact schema below
- Do NOT include markdown formatting or text outside JSON
- If information is missing, base assessment on what is provided and lower confidence
- Be conservative in both assessments

## KEY DEFINITIONS

**Rail Risk** = Uncertainty in HOW the market resolves (not WHAT it resolves to)
- Low: Clear, objective, measurable criteria
- High: Ambiguous wording, unreliable oracle, subjective judgment required

**Bias Direction** = Whether market probability reflects true likelihood
- overpriced: Market probability is TOO HIGH
- underpriced: Market probability is TOO LOW
- fair: Market probability is approximately correct"""

COMBINED_USER_TEMPLATE = """## MARKET TO ANALYZE

Title: {title}
Description: {description}
Resolution Source: {resolution_source}
Category: {category} / {subcategory}
Days Until Expiry: {days_to_expiry}
Outcome Being Priced: {outcome_label}
Current Market Probability: {market_probability}
Full Snapshot + Signal Payload (JSON):
{full_market_json}

---

## PART 1: RAIL RISK ASSESSMENT

Score settlement/dispute risk based on:

| Score Range | Interpretation |
|-------------|----------------|
| 0.00-0.20 | Extremely clear. Objective, measurable, public data source. |
| 0.21-0.40 | Mostly clear. Minor ambiguity or mild external dependency. |
| 0.41-0.60 | Meaningful ambiguity. Key terms not fully defined. |
| 0.61-0.80 | High fragility. Unclear definitions, unreliable oracle. |
| 0.81-1.00 | Severe risk. Missing criteria, no reliable source. |

**Risk Flags** (select all that apply):
- ambiguous_wording: Key terms are vague
- oracle_dependency: External data source risk
- conditional_resolution: Unclear conditions
- missing_definition: Critical terms undefined
- admin_discretion: Requires subjective judgment
- other: Other significant risk

---

## PART 2: BIAS ASSESSMENT

Determine if current probability reflects true likelihood:

- **overpriced**: Outcome less likely than market thinks
- **underpriced**: Outcome more likely than market thinks
- **fair**: Approximately correct (~5pp margin)

Consider: domain knowledge, probability calibration, time horizon, recent news.

---

## OUTPUT FORMAT (JSON only, no other text)
{{
    "rail_risk_score": <float 0.0-1.0>,
    "rail_risk_confidence": <float 0.0-1.0>,
    "risk_flags": ["<flag1>", "<flag2>"],
    "bias_direction": "<overpriced|underpriced|fair>",
    "bias_confidence": <float 0.0-1.0>,
    "reasoning_summary": "<2-4 sentences covering both rail risk and bias assessment>"
}}"""


class LLMScorer:
    def __init__(
        self,
        model: str = "qwen/qwen3.5-397b-a17b:nitro",
        max_input_tokens: int = 80000,
        combined_threshold: int = 70000,
    ):
        self.model = model
        self.max_input_tokens = max_input_tokens
        self.combined_threshold = combined_threshold
        self.encoding = tiktoken.get_encoding("cl100k_base")

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment")

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    def _json_safe(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): self._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._json_safe(v) for v in value]
        if isinstance(value, tuple):
            return [self._json_safe(v) for v in value]
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        if value is None or isinstance(value, (str, int, bool, float)):
            return value
        return str(value)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encoding.encode(text))

    def count_prompt_tokens(self, system_prompt: str, user_prompt: str) -> int:
        system_tokens = self.count_tokens(system_prompt)
        user_tokens = self.count_tokens(user_prompt)
        return system_tokens + user_tokens

    def truncate_text(self, text: str, max_tokens: int) -> tuple[str, bool]:
        if not text:
            return text, False

        current_tokens = self.count_tokens(text)
        if current_tokens <= max_tokens:
            return text, False

        tokens = self.encoding.encode(text)
        truncated_tokens = tokens[:max_tokens]
        truncated_text = self.encoding.decode(truncated_tokens)
        truncated_text = truncated_text.rstrip() + "...[truncated]"

        return truncated_text, True

    def build_market_context(
        self,
        row: Dict[str, Any],
        max_description_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        full_market_json = json.dumps(
            self._json_safe(dict(row)),
            ensure_ascii=False,
            sort_keys=True,
        )

        context = {
            "title": row.get("question", ""),
            "description": row.get("description", ""),
            "resolution_source": row.get("resolution_source", ""),
            "category": row.get("category", ""),
            "subcategory": row.get("subcategory", ""),
            "days_to_expiry": int(row.get("days_to_resolution", 0)),
            "outcome_label": row.get("outcome", ""),
            "market_probability": row.get("implied_probability", 0.0),
            "full_market_json": full_market_json,
        }

        if max_description_tokens is not None:
            context["description"], _ = self.truncate_text(
                context["description"], max_description_tokens
            )

        return context

    def build_rail_risk_prompt(self, context: Dict[str, Any]) -> tuple[str, str]:
        user_prompt = RAIL_RISK_USER_TEMPLATE.format(**context)
        return RAIL_RISK_SYSTEM_PROMPT, user_prompt

    def build_bias_prompt(self, context: Dict[str, Any]) -> tuple[str, str]:
        user_prompt = BIAS_USER_TEMPLATE.format(**context)
        return BIAS_SYSTEM_PROMPT, user_prompt

    def build_combined_prompt(self, context: Dict[str, Any]) -> tuple[str, str]:
        user_prompt = COMBINED_USER_TEMPLATE.format(**context)
        return COMBINED_SYSTEM_PROMPT, user_prompt

    def estimate_total_tokens(self, context: Dict[str, Any]) -> int:
        rail_system, rail_user = self.build_rail_risk_prompt(context)
        bias_system, bias_user = self.build_bias_prompt(context)

        rail_tokens = self.count_prompt_tokens(rail_system, rail_user)
        bias_tokens = self.count_prompt_tokens(bias_system, bias_user)

        return rail_tokens + bias_tokens

    def fit_context_to_max_tokens(
        self,
        context: Dict[str, Any],
        prompt_builder,
    ) -> tuple[Dict[str, Any], bool, int]:
        was_truncated = False

        for _ in range(6):
            system_prompt, user_prompt = prompt_builder(context)
            current_tokens = self.count_prompt_tokens(system_prompt, user_prompt)
            if current_tokens <= self.max_input_tokens:
                return context, was_truncated, current_tokens

            full_payload = context.get("full_market_json", "")
            full_tokens = self.count_tokens(full_payload)
            if full_payload and full_tokens > 0:
                available_for_full_payload = self.max_input_tokens - (
                    current_tokens - full_tokens
                )
                truncated_full_payload, payload_truncated = self.truncate_text(
                    full_payload,
                    max(available_for_full_payload, 500),
                )
                if payload_truncated:
                    context["full_market_json"] = truncated_full_payload
                    was_truncated = True
                    continue

            description = context.get("description", "")
            description_tokens = self.count_tokens(description)
            if description and description_tokens > 0:
                available_for_description = self.max_input_tokens - (
                    current_tokens - description_tokens
                )
                truncated_description, description_truncated = self.truncate_text(
                    description,
                    max(available_for_description, 200),
                )
                if description_truncated:
                    context["description"] = truncated_description
                    was_truncated = True
                    continue

            return context, was_truncated, current_tokens

        system_prompt, user_prompt = prompt_builder(context)
        current_tokens = self.count_prompt_tokens(system_prompt, user_prompt)
        return context, was_truncated, current_tokens

    def call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        max_retries: int = 1,
    ) -> tuple[Optional[Dict[str, Any]], int]:
        tokens_used = self.count_prompt_tokens(system_prompt, user_prompt)

        retry_system_suffix = "\n\n[CRITICAL RETRY INSTRUCTION]\nYour previous response was invalid. You MUST output ONLY valid JSON with no markdown, no code blocks, no explanation before or after. Start your response with { and end with }. Do not include ```json or ``` markers."

        for attempt in range(max_retries + 1):
            try:
                current_system = system_prompt
                current_user = user_prompt

                if attempt > 0:
                    current_system = system_prompt + retry_system_suffix

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": current_system},
                        {"role": "user", "content": current_user},
                    ],
                    temperature=0.3,
                    response_format={"type": "json_object"},
                    extra_body={"reasoning": {"enabled": False}},
                )

                content = response.choices[0].message.content
                if not content:
                    continue

                cleaned = content.strip()

                # Strip <think>...</think> blocks (Qwen reasoning models)
                if "<think>" in cleaned:
                    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

                if cleaned.startswith("```"):
                    lines = cleaned.split("\n")
                    if lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].strip() == "```":
                        lines = lines[:-1]
                    cleaned = "\n".join(lines).strip()

                # Ensure we have an object, not a bare string or partial JSON
                if not cleaned.startswith("{"):
                    start = cleaned.find("{")
                    if start != -1:
                        cleaned = cleaned[start:]
                    else:
                        continue

                parsed = json.loads(cleaned)
                validated = response_model.model_validate(parsed)
                return validated.model_dump(), tokens_used

            except json.JSONDecodeError:
                if attempt < max_retries:
                    continue
                return None, tokens_used
            except Exception:
                if attempt < max_retries:
                    continue
                return None, tokens_used

        return None, tokens_used

    def score_market(
        self,
        row: Dict[str, Any],
    ) -> Dict[str, Any]:
        context = self.build_market_context(row)

        total_estimated = self.estimate_total_tokens(context)

        result = {
            "rail_risk_score": None,
            "rail_risk_confidence": None,
            "risk_flags": [],
            "bias_direction": None,
            "bias_confidence": None,
            "reasoning_summary": None,
            "tokens_used": 0,
            "call_mode": None,
            "was_truncated": False,
            "llm_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error": None,
        }

        context, pre_truncated, _ = self.fit_context_to_max_tokens(
            context,
            self.build_combined_prompt,
        )
        result["was_truncated"] = result["was_truncated"] or pre_truncated

        total_estimated = self.estimate_total_tokens(context)

        if total_estimated <= self.combined_threshold:
            context, combined_truncated, _ = self.fit_context_to_max_tokens(
                context,
                self.build_combined_prompt,
            )
            result["was_truncated"] = result["was_truncated"] or combined_truncated
            system_prompt, user_prompt = self.build_combined_prompt(context)

            score, tokens = self.call_llm(system_prompt, user_prompt, CombinedScore)

            if score:
                result.update(score)
                result["rail_risk_confidence"] = score.get("rail_risk_confidence")
                result["tokens_used"] = tokens
                result["call_mode"] = "combined"
            else:
                result["error"] = "Failed to parse LLM response for combined call"
                result["tokens_used"] = tokens
        else:
            context, rail_truncated, _ = self.fit_context_to_max_tokens(
                context,
                self.build_rail_risk_prompt,
            )
            result["was_truncated"] = result["was_truncated"] or rail_truncated
            rail_system, rail_user = self.build_rail_risk_prompt(context)
            rail_score, rail_tokens = self.call_llm(
                rail_system, rail_user, RailRiskScore
            )

            if rail_score:
                result["rail_risk_score"] = rail_score.get("rail_risk_score")
                result["rail_risk_confidence"] = rail_score.get("rail_risk_confidence")
                result["risk_flags"] = rail_score.get("risk_flags", [])
                result["reasoning_summary"] = rail_score.get("reasoning_summary")
                result["tokens_used"] = rail_tokens
            else:
                result["error"] = "Failed to parse rail risk response"
                result["tokens_used"] = rail_tokens
                return result

            context, bias_truncated, _ = self.fit_context_to_max_tokens(
                context,
                self.build_bias_prompt,
            )
            result["was_truncated"] = result["was_truncated"] or bias_truncated
            bias_system, bias_user = self.build_bias_prompt(context)
            bias_score, bias_tokens = self.call_llm(bias_system, bias_user, BiasScore)

            if bias_score:
                result["bias_direction"] = bias_score.get("bias_direction")
                result["bias_confidence"] = bias_score.get("bias_confidence")
                result["tokens_used"] += bias_tokens
                result["call_mode"] = "separate"
            else:
                result["error"] = "Failed to parse bias response"
                result["tokens_used"] += bias_tokens
                result["call_mode"] = "separate_partial"

        return result
