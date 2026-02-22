from pydantic import BaseModel
from agents import Agent, Runner, set_tracing_disabled

set_tracing_disabled(True)


class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


agent = Agent(
    name="Calendar extractor",
    instructions="Extract calendar events from text",
    model="litellm/groq/openai/gpt-oss-20b",
    output_type=CalendarEvent,
)

result = Runner.run_sync(
    agent,
    "Today is the 21th Python conference on the 12/01/2024. We have Guido Van Rossum, Starky, Beefy as participants"
)
print(result.final_output)
