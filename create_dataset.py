"""
Create a dataset of 20 meeting transcripts in JSONL format.
For v1, we'll generate synthetic but realistic meeting transcripts
that include escalation scenarios.
"""
import json
import random

# Sample meeting scenarios with escalation patterns
MEETING_TEMPLATES = [
    {
        "id": "mtg_001",
        "scenario": "budget_allocation",
        "turns": [
            {"turn_id": 0, "speaker": "Alice", "text": "Good morning everyone. Let's discuss the Q4 budget allocation."},
            {"turn_id": 1, "speaker": "Bob", "text": "I think we should prioritize marketing over engineering this quarter."},
            {"turn_id": 2, "speaker": "Alice", "text": "That makes sense given our growth targets."},
            {"turn_id": 3, "speaker": "Carol", "text": "Wait, engineering needs more resources for the platform stability work."},
            {"turn_id": 4, "speaker": "Bob", "text": "Marketing ROI is higher right now. We can delay engineering."},
            {"turn_id": 5, "speaker": "Carol", "text": "That's short-sighted. The platform will crash if we don't fix it."},
            {"turn_id": 6, "speaker": "Bob", "text": "I totally disagree, this will never work."},
            {"turn_id": 7, "speaker": "Alice", "text": "Let's stay calm and look at the data."},
            {"turn_id": 8, "speaker": "Dave", "text": "Bob, you're not listening to Carol's concerns."},
            {"turn_id": 9, "speaker": "Bob", "text": "I am listening, I just think she's wrong."},
            {"turn_id": 10, "speaker": "Carol", "text": "This is exactly the problem. My team's needs are always ignored."},
            {"turn_id": 11, "speaker": "Alice", "text": "Carol, that's not true. Let's take a break."},
            {"turn_id": 12, "speaker": "Carol", "text": "I'm getting really frustrated with this pushback."},
            {"turn_id": 13, "speaker": "Dave", "text": "Maybe we should revisit this next week when everyone's calmer."},
        ]
    },
    {
        "id": "mtg_002",
        "scenario": "project_timeline",
        "turns": [
            {"turn_id": 0, "speaker": "Eve", "text": "The deadline for Project Alpha is next month. How are we tracking?"},
            {"turn_id": 1, "speaker": "Frank", "text": "We're on schedule. All milestones are green."},
            {"turn_id": 2, "speaker": "Grace", "text": "Actually, I need to push back on that. My component is delayed."},
            {"turn_id": 3, "speaker": "Frank", "text": "What? Why didn't you say something earlier?"},
            {"turn_id": 4, "speaker": "Grace", "text": "I just found out this morning. The API dependencies aren't ready."},
            {"turn_id": 5, "speaker": "Eve", "text": "This is a problem. We can't miss the deadline."},
            {"turn_id": 6, "speaker": "Frank", "text": "Grace, this affects everyone. You should have communicated sooner."},
            {"turn_id": 7, "speaker": "Grace", "text": "I'm doing my best here. The external team didn't deliver on time."},
            {"turn_id": 8, "speaker": "Frank", "text": "That's not an excuse. We need accountability."},
            {"turn_id": 9, "speaker": "Grace", "text": "I'm really upset by this accusation. I've been working overtime."},
            {"turn_id": 10, "speaker": "Eve", "text": "Let's focus on solutions, not blame."},
        ]
    },
    {
        "id": "mtg_003",
        "scenario": "team_reorganization",
        "turns": [
            {"turn_id": 0, "speaker": "Henry", "text": "We're restructuring the teams to improve efficiency."},
            {"turn_id": 1, "speaker": "Iris", "text": "What does that mean for current team members?"},
            {"turn_id": 2, "speaker": "Henry", "text": "Some people will move to different groups."},
            {"turn_id": 3, "speaker": "Jack", "text": "This sounds like layoffs in disguise."},
            {"turn_id": 4, "speaker": "Henry", "text": "No, it's just reorganization. No one is losing their job."},
            {"turn_id": 5, "speaker": "Iris", "text": "But we'll lose our current team dynamics."},
            {"turn_id": 6, "speaker": "Jack", "text": "I don't trust this. Management never tells us the full story."},
            {"turn_id": 7, "speaker": "Henry", "text": "Jack, that's unfair. I'm being transparent here."},
            {"turn_id": 8, "speaker": "Iris", "text": "I'm feeling anxious about this change."},
            {"turn_id": 9, "speaker": "Jack", "text": "We should unionize. This is how they start cutting people."},
            {"turn_id": 10, "speaker": "Henry", "text": "That's completely inappropriate. Let's end this meeting."},
        ]
    }
]

# Generate 17 more meetings with variations
def generate_meeting(meeting_id, scenario_type):
    scenarios = {
        "feature_request": [
            {"turn_id": 0, "speaker": "Alice", "text": "Users are requesting a dark mode feature."},
            {"turn_id": 1, "speaker": "Bob", "text": "That's low priority. We have bigger issues."},
            {"turn_id": 2, "speaker": "Alice", "text": "But it's been requested 500 times."},
            {"turn_id": 3, "speaker": "Bob", "text": "I don't care about the count. It's not important."},
            {"turn_id": 4, "speaker": "Alice", "text": "You're dismissing user feedback again."},
            {"turn_id": 5, "speaker": "Bob", "text": "I'm prioritizing based on impact, not popularity."},
            {"turn_id": 6, "speaker": "Alice", "text": "This is why product and engineering never align."},
        ],
        "code_review": [
            {"turn_id": 0, "speaker": "Dev1", "text": "I've submitted PR #1234 for review."},
            {"turn_id": 1, "speaker": "Dev2", "text": "The code quality is poor. Too many nested loops."},
            {"turn_id": 2, "speaker": "Dev1", "text": "It works though. Can we merge it?"},
            {"turn_id": 3, "speaker": "Dev2", "text": "No, this needs a complete refactor."},
            {"turn_id": 4, "speaker": "Dev1", "text": "That's unreasonable. It'll take another week."},
            {"turn_id": 5, "speaker": "Dev2", "text": "Quality over speed. I'm blocking this."},
            {"turn_id": 6, "speaker": "Dev1", "text": "You're being too strict. This is frustrating."},
        ],
        "resource_allocation": [
            {"turn_id": 0, "speaker": "Manager", "text": "We need to allocate developers to the new project."},
            {"turn_id": 1, "speaker": "TeamLead1", "text": "My team is already stretched thin."},
            {"turn_id": 2, "speaker": "TeamLead2", "text": "We can spare two developers."},
            {"turn_id": 3, "speaker": "TeamLead1", "text": "Why always my team? TeamLead2's team is smaller."},
            {"turn_id": 4, "speaker": "TeamLead2", "text": "We're more efficient. That's why."},
            {"turn_id": 5, "speaker": "TeamLead1", "text": "That's insulting. My team works just as hard."},
            {"turn_id": 6, "speaker": "Manager", "text": "Let's not make this personal."},
        ]
    }
    
    base = scenarios.get(scenario_type, scenarios["feature_request"])
    # Add variation by changing speaker names
    speakers = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Henry", "Iris", "Jack"]
    selected = random.sample(speakers, min(len(set(t["speaker"] for t in base)), len(speakers)))
    speaker_map = {old: new for old, new in zip(set(t["speaker"] for t in base), selected)}
    
    turns = []
    for turn in base:
        new_turn = turn.copy()
        new_turn["speaker"] = speaker_map.get(turn["speaker"], turn["speaker"])
        turns.append(new_turn)
    
    return {"id": meeting_id, "turns": turns}

def create_dataset():
    meetings = []
    
    # Add the 3 template meetings
    for template in MEETING_TEMPLATES:
        meetings.append(template)
    
    # Generate 17 more meetings
    scenario_types = ["feature_request", "code_review", "resource_allocation"]
    for i in range(4, 21):
        scenario = random.choice(scenario_types)
        meeting = generate_meeting(f"mtg_{i:03d}", scenario)
        meetings.append(meeting)
    
    # Write to JSONL
    with open("meetings.jsonl", "w", encoding="utf-8") as f:
        for meeting in meetings:
            f.write(json.dumps(meeting) + "\n")
    
    print(f"Created dataset with {len(meetings)} meetings")
    return meetings

if __name__ == "__main__":
    create_dataset()

