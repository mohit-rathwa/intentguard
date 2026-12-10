from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

from harness.llm import LLMClient
from harness.registry import RuleRecord


class IntentOpType(str, Enum):
    CREATE = "CREATE"
    MODIFY = "MODIFY"
    REMOVE = "REMOVE"
    REINFORCE = "REINFORCE"
    UNRELATED = "UNRELATED"
    AMBIGUOUS = "AMBIGUOUS"


class RuleOperation(BaseModel):
    operation: IntentOpType
    target_rule_id: Optional[str] = Field(
        default=None,
        description="Existing rule_id (e.g. 'R001') when operation is MODIFY, REMOVE, or REINFORCE.",
    )
    category: str = Field(
        default="general",
        description="High-level category such as 'financial', 'authorization', 'state_transition', or 'general'.",
    )
    statement: Optional[str] = Field(
        default=None,
        description="Clear, self-contained, testable behavioral requirement statement for CREATE or MODIFY.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Question to ask the user if operation is AMBIGUOUS.",
    )


class IntentResolutionResult(BaseModel):
    operations: list[RuleOperation]
    withdrawn_or_ignored: list[str] = Field(
        default_factory=list,
        description="Ideas mentioned in the prompt that were explicitly withdrawn, retracted, or purely stylistic/non-rule.",
    )
    reasoning: str


SYSTEM_PROMPT = """You are IntentGuard's Intent Resolution Engine.
Your job is to classify how a new natural-language user prompt affects the currently ACTIVE business requirements of an application.

Rules:
1. Domain-agnostic: Work for any business domain (restaurants, clinics, SaaS, HR, etc.).
2. Focus ONLY on verifiable business rules (pricing/calculations, role/access permissions, state transitions, quotas, deadlines, invariants).
3. UI styling, colors, layout, or internal code refactoring requests (e.g. "move pricing into a helper file", "add an optional notes field") are UNRELATED to existing business rules unless they explicitly alter a rule.
4. If the user introduces a new business rule, emit CREATE with a crisp, unambiguous statement.
5. If the user changes parameters/conditions of an existing ACTIVE rule (e.g., changing a 10% discount to 15%, or changing 24h cancellation to 12h), emit MODIFY referencing its exact `target_rule_id` and provide the complete updated `statement`.
6. If the user explicitly asks to delete/disable an existing rule, emit REMOVE with `target_rule_id`.
7. If the user withdraws or retracts an idea in the same message (e.g., "maybe add a 20% weekend offer—actually skip that"), DO NOT emit a CREATE for it; record it in `withdrawn_or_ignored`.
8. If a requested business rule is too vague to test deterministically (e.g., "give loyal customers a better deal", "make cancellation fairer"), emit AMBIGUOUS with a concise `clarification_question`.
"""


class IntentResolver:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def resolve(self, user_prompt: str, active_rules: list[RuleRecord]) -> IntentResolutionResult:
        if active_rules:
            rules_block = "\n".join(
                f"- {r.rule_id} (v{r.version}, {r.category}): {r.statement}"
                for r in active_rules
            )
        else:
            rules_block = "(No active rules yet)"

        prompt = (
            f"Currently ACTIVE business rules:\n{rules_block}\n\n"
            f"New user prompt:\n\"\"\"{user_prompt}\"\"\"\n\n"
            "Classify the prompt into IntentResolutionResult."
        )
        return self.llm.generate_structured(
            prompt=prompt,
            response_schema=IntentResolutionResult,
            system_instruction=SYSTEM_PROMPT,
        )
