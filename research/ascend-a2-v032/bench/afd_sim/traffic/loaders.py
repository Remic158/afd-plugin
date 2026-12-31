# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Loaders for two public serving traces, reduced to (t_seconds, prompt_tokens,
output_tokens) triples sorted by arrival time. Neither trace is vendored here
(see traffic/README.md for how to fetch them); point these at your local copy.
"""

from __future__ import annotations

import csv
import datetime


def load_azure_conv(path: str) -> list[tuple[float, int, int]]:
    """Azure LLM Inference Trace 2023 (conv), Splitwise (ISCA'24).

    github.com/Azure/AzurePublicDataset, data/AzureLLMInferenceTrace_conv.csv.
    One hour sample, real customer prompt/output sizes (median ~1000/~130
    tokens) -- much larger than this project's 128/32 hardware benchmark.
    """
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ts = datetime.datetime.fromisoformat(row["TIMESTAMP"])
            rows.append((ts, int(row["ContextTokens"]), int(row["GeneratedTokens"])))
    rows.sort(key=lambda r: r[0])
    t0 = rows[0][0]
    return [
        ((ts - t0).total_seconds(), max(prompt, 1), max(out, 1))
        for ts, prompt, out in rows
    ]


def load_burstgpt(path: str) -> list[tuple[float, int, int]]:
    """BurstGPT_1.csv (github.com/HPMLL/BurstGPT, release v2.0).

    61 consecutive days, ChatGPT+GPT-4 production mix. Timestamp is seconds
    from the first day. Rows with Response tokens == 0 are documented
    failures and are dropped, matching the dataset's own _without_fails_
    convention.
    """
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t = float(row["Timestamp"])
            req, resp = int(row["Request tokens"]), int(row["Response tokens"])
            if resp <= 0:
                continue
            rows.append((t, req, resp))
    rows.sort(key=lambda r: r[0])
    return rows


def clip(tokens: int, cap: int) -> int:
    return max(1, min(tokens, cap))
