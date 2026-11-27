from __future__ import annotations

import sys

import task3_spec.align as A
import task3_spec.banks as B
import task3_spec.quality as Q
import task3_spec.speceval as S
from tests.smoke_task3 import fake_load


def fake_draft(name):
    m, t, _ = fake_load("draft")
    return m, t, name


for mod in (A, B, Q, S):
    mod.load = fake_load
    mod.load_draft = fake_draft

if __name__ == "__main__":
    which = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    {"banks": B.main, "align": A.main, "spec": S.main, "quality": Q.main}[which]()
