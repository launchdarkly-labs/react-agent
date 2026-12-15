# Offline evaluations

`react-agent-seed.csv` is a starter dataset for running the `react-agent` AI
config through LaunchDarkly's offline eval Playground. It covers three
shapes: direct-answer prompts, search-required prompts, and one prompt that
verifies `{{system_time}}` was interpolated into the instructions.

## Recommended flow

Follow the [Evaluate RAG agent answers offline with LLM-as-a-judge in LaunchDarkly](https://launchdarkly.com/docs/tutorials/offline-evals?utm_source=github&utm_medium=sample_repo&utm_campaign=devrel&utm_term=agent_control&utm_content=react_agent_datasets) tutorial:

1. Open **Agent management > Agents > `react-agent`** in LaunchDarkly and
   open the **Playground**.
2. Upload `react-agent-seed.csv` as a dataset.
3. Run the `default` variation (Anthropic `claude-sonnet-5-5`) against the
   dataset as the baseline.
4. Clone `default` into a second variation that points at a **different
   model family** (for example, `openai/gpt-5-mini`) and run it against the
   same dataset.
5. Attach the built-in **Accuracy** judge with a pass threshold of **0.85**
   and compare the two runs side-by-side. Promote the winner to fallthrough
   in LaunchDarkly (or with the `configs-targeting` agent skill) only if it
   beats the baseline on Accuracy and does not regress on Relevance or
   Toxicity.

Use offline evaluations as your pre-rollout regression gate. If you need
programmatic dataset evaluation runs in Python, call `init_evaluations()` from
`launchdarkly-ai-server` 1.x to obtain an `EvaluationsModule` and execute runs
with `EvaluationsModule.run()` (along with `AIConfig` and `DatasetRow`).
