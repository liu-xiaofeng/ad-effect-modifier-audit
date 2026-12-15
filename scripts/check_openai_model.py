#!/usr/bin/env python3
"""P4 plan NF: check that the model fixed in the plan is available to the key on the official OpenAI API
(GET https://api.openai.com/v1/models/<model>). Prints the status and the model id only; the key is never printed.
usage: check_openai_model.py [model]"""
import os
import sys

import httpx

model = sys.argv[1] if len(sys.argv) > 1 else "gpt-6.2-sol"
key = os.environ.get("OPENAI_API_KEY")
if not key:
    sys.exit("OPENAI_API_KEY is not set")
r = httpx.get(f"https://api.openai.com/v1/models/{model}", headers={"Authorization": f"Bearer {key}"}, timeout=60)
print(model, r.status_code, (r.json().get("id") if r.status_code == 200 else r.text[:200]))
sys.exit(0 if r.status_code == 200 else 1)
