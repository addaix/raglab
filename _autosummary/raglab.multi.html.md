# raglab.multi

Multi-agent orchestration: one subagent per sub-task and source (ir_09 §7).

[`MultiAgentAgent`](#raglab.multi.MultiAgentAgent) is a [`SingleContextAgent`](raglab.agent.html.md#raglab.agent.SingleContextAgent) with another
way of running the plan. Each *subagent* is the same loop (formulate, retrieve,
evaluate, back-edge) over its own narrower sub-task, with its own pool and its own
[`Budget`](raglab.agent.html.md#raglab.agent.Budget); the fan-in reranker and citer are unchanged. The two
things that make it “multi” are injected:

- `split` turns one planned sub-task into the sub-tasks given to subagents
  (default: one per source);
- `dispatch` runs the subagents (default: in turn, in this thread;
  [`make_threaded_dispatch()`](#raglab.multi.make_threaded_dispatch) runs them concurrently).

It costs more than the single loop: an LLM formulator or evaluator is called once per
subagent per round instead of once per round (ir_09 §7 puts agentic fan-out near 15x
the tokens of a chat). Use it when a query is broad enough to pay for that.

```pycon
>>> from raglab import Result
>>> def source(name):
...     return lambda query, **kwargs: [Result(name, "k", 1.0, query)]
>>> agent = MultiAgentAgent(sources={n: source(n) for n in ("a", "b")})
>>> sorted(hit.artifact_id for hit in agent("q"))
['a', 'b']
```

### Module Attributes

| [`Splitter`](#raglab.multi.Splitter)   | `planned sub-task -> the sub-tasks its subagents run`                    |
|-------------------------------------------------------------|--------------------------------------------------------------------------|
| [`Dispatch`](#raglab.multi.Dispatch)   | `(subagent, sub-tasks) -> what each kept, in the order of the sub-tasks` |

### Functions

| [`split_by_source`](#raglab.multi.split_by_source)(task)                     | One sub-task per source of *task*, all with its goal (the default split).                              |
|--------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| [`make_threaded_dispatch`](#raglab.multi.make_threaded_dispatch)(\*[, max_workers]) | A [`Dispatch`](#raglab.multi.Dispatch) running subagents concurrently in threads. |

### Classes

| [`MultiAgentAgent`](#raglab.multi.MultiAgentAgent)(sources[, planner, ...])   | Fan the plan out to subagents, one per sub-task and source.   |
|---------------------------------------------------------------------------------------------|---------------------------------------------------------------|

### raglab.multi.Dispatch

`(subagent, sub-tasks) -> what each kept, in the order of the sub-tasks`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[`SearchHit`]], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)]], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[`SearchHit`]]]

### *class* raglab.multi.MultiAgentAgent(sources, planner=<function single_subtask_planner>, formulator=<function identity_formulator>, evaluator=<function passthrough_evaluator>, reranker=<function rrf_reranker>, citer=<function identity_citer>, budget=Budget(), pool_cap=<function rank_fair_cap>, run_log=None, memory=None, split=<function split_by_source>, dispatch=<class 'map'>, max_subagents=8)

Bases: [`SingleContextAgent`](raglab.agent.html.md#raglab.agent.SingleContextAgent)

Fan the plan out to subagents, one per sub-task and source.

Takes everything [`SingleContextAgent`](raglab.agent.html.md#raglab.agent.SingleContextAgent) takes, plus `split`,
`dispatch` and `max_subagents`. A planned sub-task is first narrowed to the
registered sources, at most `budget.max_sources_per_task` of them (as in the
single loop), then split. When the plan splits into more than `max_subagents`,
they are taken from each planned sub-task in turn (so a late sub-task is not the
only one cut) and the rest are not run; a warning names their sources. `max_rounds` and `max_results_per_task`
bound each subagent separately.

A `memory` is read once per goal, before any subagent starts, so that a subagent
never recalls what a sibling just kept; each one is offered the recalled hits of
its own sources (by `hit.source`: a hit stamped with a name that is not a source
of the plan is not offered).

#### dispatch

alias of `map`

#### split()

One sub-task per source of *task*, all with its goal (the default split).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)]

### raglab.multi.Splitter

`planned sub-task -> the sub-tasks its subagents run`

alias of [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)]]

### raglab.multi.make_threaded_dispatch(`*`, max_workers=None)

A [`Dispatch`](#raglab.multi.Dispatch) running subagents concurrently in threads.

Opt-in because every role and retriever is then called from several threads at
once: they must allow it (a `sqlite3` connection made in one thread, for one,
does not). The agent itself serialises its `run_log` and `memory` calls.
A subagent’s error is raised once the others have finished (the first in task
order, as `Executor.map` does).

* **Return type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)], [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[`SearchHit`]], [`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)]], [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[`SearchHit`]]]

### raglab.multi.split_by_source(task)

One sub-task per source of *task*, all with its goal (the default split).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`SubTask`](raglab.agent.html.md#raglab.agent.SubTask)]
