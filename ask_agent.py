"""Ask the Gemini agent one question:  python ask_agent.py "Why is TX-0087381 risky?" """

import sys

from payguard.agent import Agent, Toolbox
from payguard.llm import Gemini, LLMError
from payguard.scoring import load_bundle

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
try:
    reply = Agent(Gemini(), Toolbox(load_bundle())).ask(sys.argv[1])
except (FileNotFoundError, LLMError) as error:
    raise SystemExit(str(error))
for lookup in reply.lookups:
    print(f"[looked up] {lookup.tool} {lookup.arguments}")
print("\n" + reply.text)
if reply.unverified:
    print("\nCheck these yourself, no lookup backs them up:", ", ".join(reply.unverified))
