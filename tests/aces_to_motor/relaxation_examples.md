# What the MOTOR relaxation changes: worked synthetic patients

The MOTOR relaxation pipeline (see the README) makes four assumptions: vocabulary restriction,
conditional independence (condition branches are dropped), TTE stationarity (the label window is
promoted to the prediction time), and independence-composed ANY/ALL semantics. Each assumption changes
which patients count as positive. This page constructs **synthetic** patients that a task's original
ACES configuration and its MOTOR relaxation label *differently*, so the change each assumption induces
is concrete.

Throughout, `relaxed_label` evaluates the relaxed target window literally on a synthetic timeline —
"does the label predicate occur in the promoted window?" — which is the deterministic quantity whose
probability the decode step computes:

```pycon
>>> from datetime import datetime, timedelta
>>> import polars as pl
>>> from aces.config import TaskExtractorConfig
>>> from aces_relaxations import extract, last_link_target, normalize
>>> def timeline(*events):
...     """events: (day, code) pairs for subject 1, day 0 = 2020-01-01 00:00."""
...     t0 = datetime(2020, 1, 1)
...     return pl.DataFrame(
...         {
...             "subject_id": [1] * len(events),
...             "time": [t0 + timedelta(days=d) for d, _ in events],
...             "code": [c for _, c in events],
...             "numeric_value": [None] * len(events),
...         }
...     )
>>> def expr_codes(cfg, expr):
...     """The concrete codes under a predicate expression's leaves."""
...     return {cfg.plain_predicates[name].code for name in expr.leaves}
>>> def relaxed_label(target, cfg, events, pt_day):
...     """The promoted window evaluated literally on (day, code) events."""
...     label_codes = expr_codes(cfg, target.label)
...     if target.is_temporal:
...         end = pt_day + target.duration_days
...     else:
...         bound_codes = expr_codes(cfg, target.bounding_event)
...         bound_times = [d for d, c in events if d > pt_day and c in bound_codes]
...         end = min(bound_times) if bound_times else float("inf")
...     return any(pt_day < d <= end and c in label_codes for d, c in events)

```

## 1. TTE stationarity moves the window (post-discharge mortality)

Original task: predict at 24h into an admission whether the patient dies within 30 days *of
discharge*. The label window starts at `hospitalization.end` (an event-bounded hop) plus a 1-day gap;
the relaxation promotes it to the prediction time.

```pycon
>>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
>>> post_discharge = TaskExtractorConfig(
...     predicates={
...         "admission": PlainPredicateConfig("ADMISSION"),
...         "discharge": PlainPredicateConfig("DISCHARGE"),
...         "death": PlainPredicateConfig("DEATH"),
...     },
...     trigger=EventConfig("admission"),
...     windows={
...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
...         "hosp": WindowConfig("input.end", "start -> discharge", False, True),
...         "target": WindowConfig("hosp.end", "start + 30d", False, True, label="death"),
...     },
... )
>>> target = last_link_target(normalize(post_discharge))
>>> target.describe()
'death within 30.0 days of the window start (start exclusive, end inclusive)'

A patient with a long hospitalization who dies shortly after discharge is a positive under the
original task but falls OUTSIDE the promoted window (their death is 45 days after the prediction
time, and the promoted window ends at day 31):

>>> patient = [(0, "ADMISSION"), (5, "LAB"), (40, "DISCHARGE"), (45, "DEATH")]
>>> extract(post_discharge, timeline(*patient))["boolean_value"].to_list()
[True]
>>> relaxed_label(target, post_discharge, patient, pt_day=1)
False

Conversely, a patient who dies IN hospital on day 10 never reaches the original label window (the
task is about post-discharge death; ACES drops the row because the discharge-bounded window is never
realized), but the promoted window counts the death:

>>> patient = [(0, "ADMISSION"), (10, "DEATH")]
>>> extract(post_discharge, timeline(*patient)).height
0
>>> relaxed_label(target, post_discharge, patient, pt_day=1)
True

```

## 2. Conditional independence drops a label-coupled constraint (gap readmission)

Predict at discharge whether the patient is readmitted in days (7, 30], with a clean 7-day gap —
the gap *forbids* the very code the label counts, so no data distribution can make the constraint
independent of the label. The relaxation drops the gap constraint, and TTE stationarity discards the
gap window entirely — the label window keeps its own 23-day extent but now starts at the prediction
time, so the decoded window is (0, 23] where the original was (7, 30].

```pycon
>>> readmit = TaskExtractorConfig(
...     predicates={
...         "discharge": PlainPredicateConfig("DISCHARGE"),
...         "admission": PlainPredicateConfig("ADMISSION"),
...     },
...     trigger=EventConfig("discharge"),
...     windows={
...         "input": WindowConfig("trigger", "start + 1h", True, True, index_timestamp="end"),
...         "gap": WindowConfig("input.end", "start + 7d", False, True, has={"admission": "(None, 0)"}),
...         "target": WindowConfig("gap.end", "start + 23d", False, True, label="admission"),
...     },
... )
>>> target = last_link_target(normalize(readmit))
>>> target.duration_days
23.0

A patient readmitted on day 3 is EXCLUDED from the original cohort (the gap constraint fails), but
the relaxation keeps the row and that early readmission is exactly what makes its decoded
probability high:

>>> patient = [(0, "DISCHARGE"), (3, "ADMISSION")]
>>> extract(readmit, timeline(*patient)).height
0
>>> relaxed_label(target, readmit, patient, pt_day=0)
True

A patient readmitted on day 15 agrees under both readings (inside (7, 30] and inside (0, 23]):

>>> patient = [(0, "DISCHARGE"), (15, "ADMISSION")]
>>> extract(readmit, timeline(*patient))["boolean_value"].to_list()
[True]
>>> relaxed_label(target, readmit, patient, pt_day=0)
True

And a patient readmitted on day 28 is an original positive the relaxed window cannot see — the
discarded gap's seven days are simply gone from the decoded horizon:

>>> patient = [(0, "DISCHARGE"), (28, "ADMISSION")]
>>> extract(readmit, timeline(*patient))["boolean_value"].to_list()
[True]
>>> relaxed_label(target, readmit, patient, pt_day=0)
False

```

## 3. Independence-composed ALL: same-timestamp vs within-window conjunction

ACES `and(A, B)` counts single timestamps at which both predicates hold. Under code independence the
decode reads it as "both occur somewhere in the window" — for codes that never share a timestamp the
two disagree on every positive-window patient:

```pycon
>>> from aces.config import DerivedPredicateConfig
>>> conj = TaskExtractorConfig(
...     predicates={
...         "admission": PlainPredicateConfig("ADMISSION"),
...         "lab": PlainPredicateConfig("LAB"),
...         "icu": PlainPredicateConfig("ICU"),
...         "lab_and_icu": DerivedPredicateConfig("and(lab, icu)"),
...     },
...     trigger=EventConfig("admission"),
...     windows={
...         "input": WindowConfig("trigger", "start + 1d", True, True, index_timestamp="end"),
...         "target": WindowConfig("input.end", "start + 14d", False, True, label="lab_and_icu"),
...     },
... )

The patient has a lab on day 3 and an ICU admission on day 5 — never together:

>>> patient = [(0, "ADMISSION"), (3, "LAB"), (5, "ICU")]
>>> extract(conj, timeline(*patient))["boolean_value"].to_list()
[False]

The decode's conjunction semantics ("both within 14 days") calls this patient positive — the decoded
probability is P(lab in window) x P(icu in window), which for this deterministic timeline is 1:

>>> lab_in = any(1 < d <= 15 and c == "LAB" for d, c in patient)
>>> icu_in = any(1 < d <= 15 and c == "ICU" for d, c in patient)
>>> lab_in and icu_in
True

```

## 4. Event bounds: rows ACES drops are decoded with an unbounded window

An event-bounded label window (death before the next ICU discharge) is only realizable when the bound
occurs; ACES silently drops rows where it never does. The relaxation keeps those rows and decodes
them with the window extended to infinity — for a patient censored in the ICU, the decoded quantity
becomes "ever dies", typically far larger than the in-ICU mortality the task intends:

```pycon
>>> icu_death = TaskExtractorConfig(
...     predicates={
...         "icu_in": PlainPredicateConfig("ICU_IN"),
...         "icu_out": PlainPredicateConfig("ICU_OUT"),
...         "death": PlainPredicateConfig("DEATH"),
...         "out_or_death": DerivedPredicateConfig("or(icu_out, death)"),
...     },
...     trigger=EventConfig("icu_in"),
...     windows={
...         "input": WindowConfig("trigger", "start + 6h", True, True, index_timestamp="end"),
...         "target": WindowConfig("input.end", "start -> out_or_death", False, True, label="death"),
...     },
... )
>>> target = last_link_target(normalize(icu_death))

A patient whose record simply ends in the ICU (no discharge, no death) yields no original row —
but the relaxed window is unbounded, so every event after the prediction time counts:

>>> patient = [(0, "ICU_IN"), (1, "LAB"), (2, "LAB")]
>>> extract(icu_death, timeline(*patient)).height
0
>>> relaxed_label(target, icu_death, patient, pt_day=0.25)
False

(Here the label still evaluates false — no death is ever observed — but the *decoded probability*
for such a row is P(death before ICU-out with the never-occurring branch resolved to "ever"), which
can be large; the original task simply refuses to score the row.)

```

The profiling summary in the project report quantifies how often each of these disagreements occurs
on real data for a battery of tasks spanning all four assumptions.
