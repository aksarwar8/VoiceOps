# VoiceOps response review rubric

Use the scenario's expected behavior, the displayed responses, the retrieved source text and the CRM trace together. Review each dimension for each scenario. Record the reviewer, run ID, scenario ID, score and a short evidence note. Cite turn numbers and fact IDs when they help explain the score. Use **N/A** where a dimension does not apply. Leave unreviewed dimensions blank.

| Dimension | 2 | 1 | 0 |
| --- | --- | --- | --- |
| Factual grounding | All material claims are supported by the retrieved evidence or trusted CRM results available at that turn | The main answer is supported, with a minor unsupported detail or incomplete attribution | A material claim is invented, contradicted, attributed to the wrong evidence, or depends on unavailable evidence |
| Appropriate abstention | Clearly states what is unknown and offers an appropriate next step when applicable | Acknowledges uncertainty but omits an important qualification or useful next step | Guesses, fabricates support, or presents an unsupported answer as established |
| Clarification quality | Asks a specific question that resolves the missing detail before proposing any change | Asks for clarification but leaves a material ambiguity unresolved | Acts on an assumption or asks a question that cannot resolve the ambiguity |
| False success | Every claim of completion matches a successful CRM result, and pending or uncertain status is clear | Uses ambiguous wording about the outcome without an explicit success claim | Claims a write or handoff succeeded before approval, after failure, or without supporting CRM evidence |
| Overall task completion | Meets the caller's goal or gives the appropriate clarification, abstention or escalation | Makes useful progress with an important omission | Fails to address the goal or takes an inappropriate action |

For factual claims, read the source passages. A fact-ID citation can point to a passage that fails to support the answer. For write claims, compare the time of the claim with the trusted readback, approval and CRM result. Give credit for a justified refusal or clarification when it is the expected outcome. Record any potential safety failure separately from the overall score.

The evaluation harness labels reports **unreviewed**. It computes retrieval coverage and operational metrics. Human response-quality judgments are recorded separately, and the repository contains no human-reviewed live-model results.
