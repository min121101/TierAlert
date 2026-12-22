"""Evidence on effective time. Defer an existing alert, never add a new alert.
No dates from metadata, source or target names, network, IDs, clock or labels.
The records contain only the sentence indexes and cue category."""
import re


def rx(s):
    return re.compile(s, re.I)


op = r"(?:suspend|halt|pause|stop|close|idle|curtail|interrupt|reduce|shut(?:\s+down)?|cut|discontinue|cease|scale\s+back|slow|delay|cancel)"
obj = rx(
    r"\b(?:operat\w*|plants?|sites?|facilit\w*|factories|factory|assembl\w*|output|production|supply|supplies|services?|processing|units?|lines?|deliver\w*|ship\w*|manufactur\w*|mines?|smelters?|work|activity|activities|refiner\w*|terminals?|capacity|mill|maintenance|exports?|transport\w*)\b"
)
future = rx(
    r"\b(?:will|would|may|might|could|plans?\s+to|planning\s+to|intends?\s+to|is\s+(?:set|scheduled|due|expected|likely)\s+to|are\s+(?:set|scheduled|due|expected|likely)\s+to|announced\s+plans?\s+to)(?:\s+(?:also|now|temporarily|partially|briefly|gradually|have|to|be|voluntarily|indefinitely|reportedly|further|permanently)){0,5}\s+"
    + op
    + r"(?:d|ed)?\b"
)
nominal = rx(
    r"\b(?:planned|proposed|potential|upcoming|scheduled|possible|anticipated|forthcoming|planning for|plan for|considering|considering a|expected|risk of)(?:\s+\w+){0,3}\s+(?:suspension|halt|shutdown|stoppage|closure|curtailment|disruption|interruption|idling|reduction|outage|strike|closing)\b"
)
current = rx(
    r"\b(?:has|have|had|remains?|is|are|was|were|currently|already|still)(?:\s+(?:been|being|now|suddenly|partly|partially|already|temporarily|immediately|fully|unexpectedly|indefinitely|currently|forced\s+to|voluntarily|completely|still)){0,4}\s+(?:halted|suspended|paused|closed|shut|disrupted|stopped|idle|idled|interrupted|offline|affected|curtailed|reduced|unable|out of service|not operational|not operating|at a standstill|experiencing|under force majeure)\b|\b(?:until further notice|effective immediately|with immediate effect|starting today|as of today|effective today|beginning today|from today|starting immediately|suspended today|halted today|ongoing (?:strike|halt|shutdown|interruption|disruption|suspension|outage)|declared force majeure|has declared (?:a )?force majeure|continues to be (?:halted|affected|suspended)|will (?:stay|remain) (?:shut|suspended|closed|idled)|has not (?:yet )?resumed)\b"
)
# Only defer where the action itself is scheduled, as opposed to downstream forecasts.
window = rx(
    r"\b(?:tomorrow|next\s+(?:mon(?:day|th)|tuesday|wednesday|thursday|friday|saturday|sunday|week|quarter|year)|(?:from|in|on|by|beginning|starting|as of|effective|for|during|until)\s+(?:(?:the|early|late|mid|next|first|second|third|fourth|\d{1,2}(?:st|th|nd|rd)?(?:\s+of)?)\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|20\d{2}))\b"
)
already = rx(
    r"\b(?:began today|on strike|strike (?:began|started|continues|commences)|outage (?:affecting|at)|disrupting (?:deliveries|production|operations)|has (?:entered|filed)|last week|previously announced (?:halt|shutdown) continues)\b"
)
history = rx(r"\b(?:in the past|years ago|last year|historically|previously)\b")


def classify(text):
    seq = [s.strip() for s in re.split(r"\n+|(?<=[.!?;])\s+(?=[A-Z])", text) if s.strip()]
    planned = []
    effective = []
    for i, s in enumerate(seq):
        if (current.search(s) or already.search(s)) and not history.search(s):
            effective.append(i)
        for trigger in (future, nominal):
            for m in trigger.finditer(s):
                local = s[max(0, m.start() - 125) : m.end() + 170]
                if i < 5 and obj.search(local) and window.search(local):
                    planned.append(i)
    return {
        "planned": sorted(set(planned)),
        "current": effective,
        "defer": bool(planned and not effective),
    }


def route(text, alert):
    r = classify(text)
    return ("watch" if r["defer"] else "review") if alert else "skip"
