"""Run GEPA's optimize_anything search under the EvoServe timing loop.

The engine is built once and its seed evaluated by GEPA itself. Each EvoServe attempt is one
GEPA reflective-mutation step, composed from GEPA's own selector, sampler, adapter, proposer,
acceptance criterion and valset path; a lock keeps GEPA's state consistent when attempts overlap.
"""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import ContextVar, copy_context
from dataclasses import replace
import importlib
from pathlib import Path
from statistics import mean
import sys
import threading
import time
import uuid

from openai import (APIConnectionError, AsyncOpenAI, AuthenticationError, DefaultAsyncHttpxClient, NotFoundError,
                    PermissionDeniedError)
import yaml

from evoserve import TaskSpec, run
from evoserve.pool import notify_inference_done
from evoserve.requests import (async_on_request, async_on_response, call_context, current_tags,
                               measure_tokens, measured_completion, token_total)
from evoserve.state import ArchiveState, Candidate, Program, Result
from evoserve.winner import write_winner
from gepa.core.adapter import invoke_batch_evaluate
from gepa.core.state import ValsetEvaluation, new_iteration_id
from gepa.gepa_launcher import EngineConfig, GEPAConfig, ReflectionConfig, build_optimize_anything
from gepa.proposer.base import CandidateProposal

# Names the evaluation that the batch evaluator is running: "initial" or "<candidate>/<stage>".
_label = ContextVar("gepa_evaluation_label")


def split_blocks(text):
    """Return the fixed text around each EVOLVE-BLOCK and the block bodies."""
    parts, current = [], []
    for line in text.splitlines(keepends=True):
        if "EVOLVE-BLOCK-END" in line:
            parts.append("".join(current))
            current = []
        current.append(line)
        if "EVOLVE-BLOCK-START" in line:
            parts.append("".join(current))
            current = []
    parts.append("".join(current))
    return parts[0::2], parts[1::2]


def assemble(fixed, candidate):
    blocks = [candidate[f"block_{i}"] for i in range(1, len(fixed))]
    blocks = [b if not b or b.endswith("\n") else b + "\n" for b in blocks]
    return fixed[0] + "".join(block + text for block, text in zip(blocks, fixed[1:]))


def summary(results):
    """Metrics and artifacts of one evaluation; a multi-example evaluation reports its mean."""
    if len(results) == 1:
        side_info = results[0][1]
        return side_info.get("metrics", {"combined_score": results[0][0]}), side_info.get("artifacts", {})
    return {"combined_score": mean(score for score, _ in results)}, {}


class GEPASteps:
    mode = "async"

    def __init__(self, spec):
        self.spec = spec
        self.lock = threading.Lock()
        self.records, self.metrics = {}, {}
        self.traces = {}  # One-example workloads: the traced evaluation of each program, reused as its parent score.
        self.stopped = False
        self.session = ExitStack()

    async def start(self, capacity):
        spec = self.spec
        sys.path.insert(0, str(spec.workload))
        self.evaluator = importlib.import_module("evaluator")
        seed_file, = spec.workload.glob("initial_program.*")
        self.programs, self.suffix = spec.task_dir / "output/programs", seed_file.suffix
        self.fixed, blocks = split_blocks(seed_file.read_text())
        config = yaml.safe_load((spec.workload / "config.yaml").read_text())
        objective = (config.get("gepa") or {}).get("objective") or config["prompt"]["system_message"]
        self.executor = ThreadPoolExecutor(capacity)
        self.loop = asyncio.get_running_loop()
        self.client = AsyncOpenAI(api_key="local", base_url=spec.endpoint, max_retries=0,
                                  timeout=spec.algorithm.get("request_timeout", 1800),
                                  http_client=DefaultAsyncHttpxClient(event_hooks={
                                      "request": [async_on_request], "response": [async_on_response]}))
        try:
            await self._setup(spec, blocks, objective)
        except BaseException:
            self.session.close()
            raise

    async def _setup(self, spec, blocks, objective):
        if hasattr(self.evaluator, "session"):
            self.session.enter_context(self.evaluator.session(spec.task_dir))
        self.examples = self.evaluator.examples() if hasattr(self.evaluator, "examples") else None
        settings = GEPAConfig(
            engine=EngineConfig(run_dir=str(spec.task_dir / "output/gepa_state"), seed=spec.seed),
            reflection=ReflectionConfig(reflection_lm=self._reflect))
        self.engine, _ = build_optimize_anything(
            {f"block_{i}": block for i, block in enumerate(blocks, 1)}, batch_evaluator=self._evaluate,
            dataset=self.examples,
            objective=objective, config=settings)
        self.proposer = self.engine.reflective_proposer
        self.engine.request_stop()  # run() then only evaluates the seed and builds the state.
        self.state = await self._in_thread(self.engine.run, "initial")
        self.ids = {0: "initial"}
        self.metrics["initial"] = summary(self.records["initial"])[0]

    async def _in_thread(self, function, label, *args):
        context = copy_context()
        context.run(_label.set, label)
        return await asyncio.get_running_loop().run_in_executor(self.executor, context.run, function, *args)

    def _evaluate(self, pairs):
        """GEPA's batch evaluator: score one program on the given examples."""
        candidate = pairs[0][0]
        label = _label.get()
        path = self.programs / label / f"program{self.suffix}"
        path.parent.mkdir(parents=True)
        path.write_text(assemble(self.fixed, candidate))
        if hasattr(self.evaluator, "evaluate_examples"):
            results = self.evaluator.evaluate_examples(str(path), [example for _, example in pairs], label)
        else:
            result = self.evaluator.evaluate(str(path))
            metrics = result if isinstance(result, dict) else result.metrics
            artifacts = {} if isinstance(result, dict) else (result.artifacts or {})
            results = [(metrics["combined_score"], {"metrics": metrics, "artifacts": artifacts})]
        self.records[label] = results
        return results

    def _reflect(self, prompt):
        """GEPA's reflection model: the request runs on the task's event loop, which cancels it on exit."""
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        future = asyncio.run_coroutine_threadsafe(self._complete(messages), self.loop)
        while True:
            try:
                return future.result(timeout=1)
            except TimeoutError:
                if self.loop.is_closed():  # The task ended before it ran or finished this request.
                    raise asyncio.CancelledError from None

    def _check_running(self):
        if self.stopped:  # The task has stopped; nothing reads this attempt any more.
            raise asyncio.CancelledError

    async def _complete(self, messages):
        spec, options = self.spec, self.spec.algorithm
        kwargs = {key: options[key] for key in ("max_tokens", "temperature", "reasoning_effort") if key in options}
        response = await measured_completion(self.client, model=spec.served_model_name, messages=messages,
                                             seed=spec.seed, **kwargs)
        values = current_tags()
        if "evoserve_reservation" in values:
            await notify_inference_done(spec.allocation, values)
        return response.choices[0].message.content

    def archive(self):
        with self.lock:
            policy, state = self.engine.val_evaluation_policy, self.state
            programs = tuple(Program(self.ids[i], policy.get_valset_score(i, state))
                             for i in range(len(state.program_candidates)))
            best = policy.get_valset_score(policy.get_best_program(state), state)
        return ArchiveState(programs, best)

    def program_metrics(self, program_id):
        return self.metrics.get(program_id)

    def recombine(self, attempt):
        with self.lock:
            state, proposer = self.state, self.proposer
            state.i += 1  # The batch sampler draws each iteration's minibatch from state.i.
            iteration = new_iteration_id()
            state.full_program_trace.append({"i": state.i, "iteration_id": iteration})
            parent = proposer.candidate_selector.select_candidate_idx(state)
            example_ids = proposer.batch_sampler.next_minibatch_ids(proposer.trainset, state)
            components = proposer.module_selector(state, [], [], parent, state.program_candidates[parent])
        return Candidate(uuid.uuid4().hex, attempt, None, self.ids[parent],
                         (parent, example_ids, components, iteration))

    async def execute(self, candidate, values):
        with call_context(values), measure_tokens(candidate.id) as requests:
            result = await self._in_thread(self._attempt, None, candidate)
            return replace(result, output_tokens=token_total(requests))

    def _attempt(self, candidate):
        parent_idx, example_ids, components, iteration = candidate.payload
        engine, proposer, state = self.engine, self.proposer, self.state
        parent = state.program_candidates[parent_idx]
        batch, seconds = proposer.trainset.fetch(example_ids), {}
        single = self.examples is None  # One example: every minibatch is the whole validation set.

        def evaluate(program, stage):
            self._check_running()
            _label.set(f"{candidate.id}/{stage}")
            started = time.time()
            (evaluation,) = invoke_batch_evaluate(engine.adapter, [(program, batch)], capture_traces=True)
            seconds[stage] = time.time() - started
            with self.lock:
                state.increment_evals(len(example_ids))
            return evaluation

        # A one-example parent was already scored on this example; only the seed lacks a traced evaluation.
        before = self.traces.get(parent_idx) if single else None
        if before is None:
            before = evaluate(parent, "parent")
            if single:
                self.traces.setdefault(parent_idx, before)
        dataset = engine.adapter.make_reflective_dataset(parent, before, components)
        started = time.time()
        try:
            texts = proposer.propose_new_texts(parent, dataset, components)[0]
        except (APIConnectionError, AuthenticationError, NotFoundError, PermissionDeniedError):
            raise  # An unreachable or misconfigured endpoint stops the task instead of failing every attempt.
        except Exception as error:  # GEPA skips a proposal whose reflection fails.
            self._check_running()
            return Result(candidate.id, error=f"Reflection failed: {error}"[:2000],
                          inference_seconds=time.time() - started, parent_id=candidate.parent_id)
        reflection = time.time() - started
        child = {**parent, **texts}
        after = evaluate(child, "child")
        proposal = CandidateProposal(child, [parent_idx], example_ids, before.scores, after.scores)
        with self.lock:
            accepted = engine.acceptance_criterion.should_accept(proposal, state)

        score, scored = None, None
        if accepted:
            if single:  # The child's minibatch evaluation is its validation evaluation.
                by_id = lambda values: dict(zip(example_ids, values)) if values is not None else None
                valset_evaluation = ValsetEvaluation(by_id(after.outputs), by_id(after.scores),
                                                     by_id(after.objective_scores))
                count, stage = 0, "child"
            else:
                self._check_running()
                _label.set(f"{candidate.id}/validation")
                started = time.time()
                (valset_evaluation, count), = engine._evaluate_programs_on_valset([child], state)
                seconds["validation"] = time.time() - started
                stage = "validation"
            with self.lock:
                self._check_running()
                index, _ = engine._add_evaluated_program(child, state, [parent_idx], valset_evaluation, count,
                                                         iteration_id=iteration)
                self.ids[index] = candidate.id
                score = engine.val_evaluation_policy.get_valset_score(index, state)
            if single:
                self.traces[index] = after
            scored = self.records[f"{candidate.id}/{stage}"]
        elif len(example_ids) == len(engine.valset):  # The batch is the whole validation set.
            score, scored = mean(after.scores), self.records[f"{candidate.id}/child"]
        metrics, artifacts = summary(scored) if scored else ({}, {})
        if accepted:
            self.metrics[candidate.id] = metrics
        gepa = dict(components=components, examples=list(batch) if self.examples else [], parent_scores=before.scores,
                    child_scores=after.scores, accepted=accepted, seconds=seconds)
        return Result(candidate.id, score=score, admitted=accepted, inference_seconds=reflection,
                      evaluation_seconds=sum(seconds.values()), metrics=metrics, child_id=candidate.id,
                      admitted_at=time.time() if accepted else None, artifacts={**artifacts, "gepa": gepa},
                      parent_id=candidate.parent_id)

    async def stop(self):
        self.stopped = True
        try:
            with self.lock:
                policy, state = self.engine.val_evaluation_policy, self.state
                best = policy.get_best_program(state)
                path = self.spec.task_dir / "output/best" / f"best_program{self.suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(assemble(self.fixed, state.program_candidates[best]))
                write_winner(self.spec.task_dir, path, policy.get_valset_score(best, state),
                             self.metrics[self.ids[best]])
                state.save(self.engine.run_dir)
        finally:
            self.executor.shutdown(wait=False)
            try:
                await self.client.close()
            finally:
                self.session.close()


def main(task_dir):
    spec = TaskSpec.load(task_dir)
    return asyncio.run(run(GEPASteps(spec), spec))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    main(parser.parse_args().task_dir)
