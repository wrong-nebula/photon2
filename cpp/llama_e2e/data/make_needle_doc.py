#!/usr/bin/env python3
# Copyright 2026 photon2 Contributors
# Licensed under the Apache License, Version 2.0 (Apache-2.0)
"""Write needle_doc.txt, needle_qa.tsv and needle_qa_paraphrase.tsv: an invented station
handbook with facts to ask for.

The text is made up for this test. Each fact that a question asks for stands in one
sentence, and facts of the same kind (other door codes, other radio channels, other
intervals) stand elsewhere in the document, so that a question cannot be answered from
the wrong passage. needle_qa.tsv asks in the words of the document, needle_qa_paraphrase.tsv
asks for the same facts in other words, which is harder for a selection by shared terms.
Deterministic: run it again to get the same files.

    python3 make_needle_doc.py [--sections 46]
"""

import argparse
import pathlib
import random

FILLER = {
    "Power": [
        "The main array feeds the battery hall through two inverters, and only one of them may be serviced at a time.",
        "Loads above {n} kilowatts are logged by the duty engineer and reviewed at the end of the week.",
        "When the wind stays below the cut-in speed for more than a day, the heating in the storage wing is lowered first.",
        "Battery strings are balanced on {day}, and the hall stays closed to visitors while the work goes on.",
        "A fault on the west feeder trips the laundry and the workshop before anything in the living quarters.",
        "The duty engineer writes the state of charge on the board by the canteen door every morning.",
        "Portable heaters are not allowed in the bunk rooms, because they upset the load forecast.",
    ],
    "Water": [
        "Meltwater is drawn from the upper tank, settled for a night and then passed through the sand beds.",
        "Showers are limited to {n} minutes while the lower tank is below the red line.",
        "Grey water from the kitchen goes to the greenhouse loop and never back to the drinking supply.",
        "The pump house is checked for ice on {day}, even when the forecast is mild.",
        "Anyone who notices a metallic taste reports it to the duty engineer the same day.",
        "Samples from both tanks are sealed, labelled and kept cold until the next vessel can take them.",
        "The valve wheel by the boiler is painted yellow so that it can be found in poor light.",
    ],
    "Radio": [
        "The radio room is staffed from six in the morning until the evening weather bulletin has been read back.",
        "Routine traffic is kept short, and personal calls wait until the scheduled window on {day}.",
        "A written log of every contact is kept, with the time, the station called and the name of the operator.",
        "The antenna mast is lowered when gusts above {n} knots are forecast.",
        "Handheld sets are charged in the rack by the door and signed out for any trip beyond the fence.",
        "If the main set fails, the operator moves to the spare in the survey office and repeats the last message.",
        "Field parties call in at noon and again before they turn back.",
    ],
    "Kitchen": [
        "The cook posts the menu for the week on {day} and takes requests until that evening.",
        "Fresh vegetables from the greenhouse are used first, and tins are kept for the weeks between vessels.",
        "The cold store is opened as seldom as possible, and never left with the inner door ajar.",
        "Each crew member takes a turn at the dishes, {n} days in a row, as listed on the rota.",
        "Bread is baked before breakfast, so the ovens are warm when the first shift comes in.",
        "Leftovers are labelled with the day they were made and thrown out after three days.",
        "Allergies are written on the card inside the pantry door, and new arrivals add theirs on the first day.",
    ],
    "Safety": [
        "Nobody leaves the fence line alone, and every party carries a sled with a tent and a stove.",
        "Fire drills are held without warning, about {n} times each season.",
        "The muster point is the vehicle shed, or the canteen if the shed itself is on fire.",
        "Extinguishers are weighed on {day}, and any that has lost pressure is swapped at once.",
        "Whoever finds a door iced shut tells the watch, so that the hinges can be warmed before night.",
        "Ropes between the buildings are strung as soon as visibility drops below the length of the yard.",
        "The first aid cabinet in each corridor is sealed with a paper strip, and a broken strip is reported.",
    ],
    "Vehicles": [
        "The tracked carrier is warmed for a quarter of an hour before it moves, whatever the hurry.",
        "Fuel for the sleds is drawn from the green drums, never from the tank that serves the heaters.",
        "Each vehicle has a card that lists its last service and the name of the mechanic.",
        "Tracks are checked for tension on {day}, and the result goes into the shed log.",
        "A carrier that has broken through thin ice is left where it stands until the mechanic has seen it.",
        "Loads are tied down by two people, and the second one checks the knots of the first.",
        "No vehicle carries more than {n} people, including the driver.",
    ],
    "Science": [
        "Ice cores are logged the hour they are drilled, with depth, length and the initials of the driller.",
        "The magnetometer hut is a quiet zone, and nothing made of steel is carried within {n} metres of it.",
        "Balloon launches are at noon and at midnight, and the data is sent on before the next one.",
        "Instruments on the roof are brushed free of rime on {day}, more often after a storm.",
        "Samples for the mainland are packed in the grey crates, which fit the hold of every vessel.",
        "Visitors to the laboratories wear the blue overshoes kept in the box by the inner door.",
        "A notebook that leaves the station is copied first, and the copy stays in the library.",
    ],
    "Quarters": [
        "Quiet hours begin when the generator note drops in the evening and end with the breakfast bell.",
        "Bunks are assigned by the station leader, and swaps are entered in the book in the hall.",
        "Laundry is done by corridor, the east corridor on {day} and the west one the day after.",
        "Boots stay in the porch, where the racks have room for {n} pairs.",
        "The library is open at all hours, and a book is returned before another one is taken.",
        "Films are shown in the canteen once the tables have been cleared and wiped.",
        "Anyone who feels unwell tells the watch, even at night and even if it seems minor.",
    ],
    "Supplies": [
        "Stores are counted when a vessel has left and again half way to the next one.",
        "Crates are stacked no more than {n} high, with the heaviest at the bottom.",
        "Anything taken from the store is entered in the ledger by the person who takes it.",
        "Spare parts for the heaters are kept apart from the rest, on the shelves nearest the door.",
        "Requests for the next vessel are handed in by {day}, so that the list can be radioed in good time.",
        "Empty drums are crushed and stored behind the shed until they can be shipped out.",
        "The quartermaster keeps a short list of things that must never run out, and checks it every week.",
    ],
    "Weather": [
        "The observer reads the instruments every three hours and enters the values before doing anything else.",
        "A storm warning is announced in the canteen and chalked on the board in the porch.",
        "Outdoor work stops when the wind chill falls below minus {n} degrees.",
        "Snow is cleared from the roof hatches on {day}, and after every heavy fall.",
        "The anemometer on the mast is compared with the handheld one whenever the two can be read together.",
        "Whiteout drills are run in the yard, with the fence as the limit.",
        "Forecasts from the mainland arrive with the evening traffic and are pinned beside the menu.",
    ],
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# (topic, sentence, question, expected answer, the question in other words)
NEEDLES = [
    ("Safety", "The access code for the cryogenics lab is 7314.",
     "What is the access code for the cryogenics lab?", "7314",
     "Which number opens the door of the low-temperature laboratory?"),
    ("Power", "The backup generator in Bay 3 runs on the biodiesel blend B20.",
     "Which fuel does the backup generator in Bay 3 run on?", "B20",
     "What powers the standby engine in the third bay?"),
    ("Radio", "The emergency channel of the station is 156.425 MHz.",
     "What is the frequency of the station's emergency channel?", "156.425",
     "Which radio frequency should be used in a crisis?"),
    ("Quarters", "The medical officer this season is Dr. Ilse Brandvold.",
     "Who is the medical officer this season?", "Brandvold",
     "Which doctor looks after the crew this winter?"),
    ("Supplies", "The resupply vessel Kestrel Arrow is due on the 14th of March.",
     "On which date is the resupply vessel Kestrel Arrow due?", "14th of March",
     "When will the Kestrel Arrow arrive?"),
    ("Water", "The water reclamation unit has to be flushed every 40 days.",
     "How often does the water reclamation unit have to be flushed?", "40 days",
     "After how many days must the reclamation system be cleaned out?"),
    ("Science", "The passphrase for the telemetry uplink is amber-falcon-92.",
     "What is the passphrase for the telemetry uplink?", "amber-falcon-92",
     "Which secret phrase unlocks the link that sends the telemetry?"),
    ("Vehicles", "Spare drill bits are kept in locker C-17 of the machine shop.",
     "In which locker are the spare drill bits kept?", "C-17",
     "Where can I find replacement bits for the drill?"),
]

# facts of the same kind as the needles, which no question asks for
DISTRACTORS = [
    ("Safety", "The access code for the seed vault is 2086."),
    ("Safety", "The access code for the machine shop is 5591."),
    ("Radio", "The access code for the radio room is 9402."),
    ("Power", "The main generator in Bay 1 runs on arctic diesel."),
    ("Vehicles", "The crane in Bay 2 runs on the hydraulic fluid HV46."),
    ("Radio", "The weather bulletin is read on 162.550 MHz."),
    ("Radio", "The supply vessels listen on 157.100 MHz."),
    ("Quarters", "The station leader this season is Tomas Eklund."),
    ("Kitchen", "The cook this season is Marit Solheim."),
    ("Supplies", "The fuel tanker Grey Petrel is due on the 2nd of May."),
    ("Supplies", "The survey vessel North Wren is due on the 27th of January."),
    ("Water", "The sand beds have to be raked every 15 days."),
    ("Water", "The filters of the drinking supply have to be replaced every 90 days."),
    ("Science", "The passphrase for the seismic archive is copper-heron-37."),
    ("Radio", "The passphrase for the satellite modem is slate-otter-58."),
    ("Vehicles", "Spare track pins are kept in locker A-04 of the vehicle shed."),
    ("Science", "Spare core barrels are kept in locker D-21 of the drill hut."),
]


def build(n_sections: int, seed: int = 7):
    rng = random.Random(seed)
    topics = list(FILLER)

    # one section per needle, evenly spread, never the first two or the last two sections
    slots = [round(2 + i * (n_sections - 5) / (len(NEEDLES) - 1)) for i in range(len(NEEDLES))]
    order = list(range(len(NEEDLES)))
    rng.shuffle(order)
    needle_at = {slot: NEEDLES[i] for slot, i in zip(slots, order)}

    free = [s for s in range(1, n_sections - 1) if s not in needle_at]
    rng.shuffle(free)
    distractor_at = {}
    for i, d in enumerate(DISTRACTORS):
        distractor_at.setdefault(free[i % len(free)], []).append(d)

    lines = ["Halvard Ridge Station: Handbook for the Winter Crew", ""]
    lines.append(
        "This handbook is read by every member of the winter crew before the last vessel leaves. "
        "It is kept short on purpose. Where it is silent, ask the station leader."
    )
    lines.append("")

    for s in range(n_sections):
        if s in needle_at:
            topic = needle_at[s][0]
        elif s in distractor_at:
            topic = distractor_at[s][0][0]
        else:
            topic = topics[s % len(topics)]
        pool = FILLER[topic][:]
        rng.shuffle(pool)
        sentences = [t.format(n=rng.randrange(3, 60), day=rng.choice(DAYS)) for t in pool[: rng.randrange(4, 7)]]
        extra = [needle_at[s][1]] if s in needle_at else []
        extra += [d[1] for d in distractor_at.get(s, [])]
        for e in extra:
            sentences.insert(rng.randrange(1, len(sentences)), e)
        lines.append(f"Section {s + 1}. {topic}")
        lines.append(" ".join(sentences))
        lines.append("")

    doc = "\n".join(lines).rstrip() + "\n"
    qa = "".join(f"{q}\t{a}\t{sent}\n" for _, sent, q, a, _ in NEEDLES)
    qa_para = "".join(f"{p}\t{a}\t{sent}\n" for _, sent, _, a, p in NEEDLES)
    return doc, qa, qa_para


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", type=int, default=46)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()
    doc, qa, qa_para = build(args.sections)
    header = "# question <TAB> expected answer <TAB> the sentence in needle_doc.txt that holds it\n"
    (args.out_dir / "needle_doc.txt").write_text(doc, encoding="utf-8")
    (args.out_dir / "needle_qa.tsv").write_text(header + qa, encoding="utf-8")
    (args.out_dir / "needle_qa_paraphrase.tsv").write_text(header + qa_para, encoding="utf-8")
    print(f"{len(doc)} characters, {len(doc.split())} words, {len(NEEDLES)} questions")


if __name__ == "__main__":
    main()
