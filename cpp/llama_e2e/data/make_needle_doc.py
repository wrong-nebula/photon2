#!/usr/bin/env python3
# Copyright 2026 photon2 Contributors
# Licensed under the Apache License, Version 2.0 (Apache-2.0)
"""Write the documents and question files of the needle test: two invented handbooks with
facts to ask for.

The texts are made up for this test. Each fact that a question asks for stands in one
sentence, and facts of the same kind (other door codes, other radio channels, other
intervals) stand elsewhere in the document, so that a question cannot be answered from
the wrong passage. A `_qa.tsv` file asks in the words of the document, a `_qa_paraphrase.tsv`
file asks for the same facts in other words, which is harder for a selection by shared terms.

    needle_doc.txt    a station handbook, with needle_qa.tsv and needle_qa_paraphrase.tsv
                      (8 facts) and needle_qa_more.tsv and needle_qa_more_paraphrase.tsv
                      (the 17 other facts of the same kinds)
    needle2_doc.txt   a clinic handbook, with needle2_qa.tsv and needle2_qa_paraphrase.tsv
                      (20 facts, four of each kind)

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

# facts of the same kind as the needles: (topic, sentence, question, expected answer, the question
# in other words). needle_qa.tsv does not ask for them, needle_qa_more.tsv does.
DISTRACTORS = [
    ("Safety", "The access code for the seed vault is 2086.",
     "What is the access code for the seed vault?", "2086",
     "Which digits let me into the room where the seeds are stored?"),
    ("Safety", "The access code for the machine shop is 5591.",
     "What is the access code for the machine shop?", "5591",
     "What do I punch in to enter the workshop with the machines?"),
    ("Radio", "The access code for the radio room is 9402.",
     "What is the access code for the radio room?", "9402",
     "What do I key in to get into the communications room?"),
    ("Power", "The main generator in Bay 1 runs on arctic diesel.",
     "Which fuel does the main generator in Bay 1 run on?", "arctic diesel",
     "What does the primary power unit in the first bay burn?"),
    ("Vehicles", "The crane in Bay 2 runs on the hydraulic fluid HV46.",
     "Which fluid does the crane in Bay 2 run on?", "HV46",
     "What kind of oil is used in the lifting machine in the second bay?"),
    ("Radio", "The weather bulletin is read on 162.550 MHz.",
     "On which frequency is the weather bulletin read?", "162.550",
     "Where on the dial can I hear the forecast being broadcast?"),
    ("Radio", "The supply vessels listen on 157.100 MHz.",
     "On which frequency do the supply vessels listen?", "157.100",
     "How do I reach the ships that bring our provisions by radio?"),
    ("Quarters", "The station leader this season is Tomas Eklund.",
     "Who is the station leader this season?", "Eklund",
     "Who is in charge of the base this winter?"),
    ("Kitchen", "The cook this season is Marit Solheim.",
     "Who is the cook this season?", "Solheim",
     "Who prepares the meals for the crew this winter?"),
    ("Supplies", "The fuel tanker Grey Petrel is due on the 2nd of May.",
     "On which date is the fuel tanker Grey Petrel due?", "2nd of May",
     "When does the Grey Petrel get here?"),
    ("Supplies", "The survey vessel North Wren is due on the 27th of January.",
     "On which date is the survey vessel North Wren due?", "27th of January",
     "What day is the North Wren expected?"),
    ("Water", "The sand beds have to be raked every 15 days.",
     "How often do the sand beds have to be raked?", "15 days",
     "What is the interval for combing the sand filtration layers?"),
    ("Water", "The filters of the drinking supply have to be replaced every 90 days.",
     "How often do the filters of the drinking supply have to be replaced?", "90 days",
     "After how long should the cartridges for the potable water be swapped?"),
    ("Science", "The passphrase for the seismic archive is copper-heron-37.",
     "What is the passphrase for the seismic archive?", "copper-heron-37",
     "Which secret words open the store of earthquake recordings?"),
    ("Radio", "The passphrase for the satellite modem is slate-otter-58.",
     "What is the passphrase for the satellite modem?", "slate-otter-58",
     "Which secret phrase do I need for the box that links us to the satellites?"),
    ("Vehicles", "Spare track pins are kept in locker A-04 of the vehicle shed.",
     "In which locker are the spare track pins kept?", "A-04",
     "Where are the replacement pins for the tracks stored?"),
    ("Science", "Spare core barrels are kept in locker D-21 of the drill hut.",
     "In which locker are the spare core barrels kept?", "D-21",
     "Where do we keep extra barrels for coring?"),
]

STATION_HEAD = [
    "Halvard Ridge Station: Handbook for the Winter Crew",
    "",
    "This handbook is read by every member of the winter crew before the last vessel leaves. "
    "It is kept short on purpose. Where it is silent, ask the station leader.",
    "",
]

# ---------------------------------------------------------------------------------------------
# The second document: another subject, other words, and four facts of each of five kinds.
# ---------------------------------------------------------------------------------------------

CLINIC_FILLER = {
    "Reception": [
        "The front desk opens half an hour before the first appointment and closes when the last patient has left.",
        "Patients who arrive more than {n} minutes late are offered the next free slot rather than squeezed in.",
        "Every caller is asked for a date of birth before any detail of a record is discussed.",
        "The waiting room is tidied at noon and again before the evening session.",
        "Interpreters are booked on {day} for the week ahead, and the list hangs behind the desk.",
        "Prams and wheelchairs go by the side entrance, where the ramp is.",
        "A patient who becomes upset is taken to the quiet room rather than argued with at the desk.",
    ],
    "Pharmacy": [
        "Repeat prescriptions are signed in the afternoon and are ready for collection two working days later.",
        "The controlled drugs cupboard is opened by two people, and both of them sign the register.",
        "Stock is counted on {day}, and anything close to its expiry date is moved to the front shelf.",
        "Vaccines travel in the blue cool boxes and never stay out of a fridge for more than {n} minutes.",
        "Samples left by drug company representatives are handed to the pharmacist and not put on the shelves.",
        "A prescription that cannot be read is sent back to the prescriber, and nobody guesses.",
        "Returned medicines go into the green bin, which is collected by the licensed carrier.",
    ],
    "Laboratory": [
        "Blood samples are labelled at the chair, before the patient stands up.",
        "The courier collects twice a day, and samples that miss the second run are stored cold overnight.",
        "Results marked urgent are phoned to the duty doctor and not left in the inbox.",
        "The centrifuge is balanced before every run and wiped down on {day}.",
        "Urine pots are kept in the cabinet by the door, with the oldest box at the front.",
        "No more than {n} samples go into one transport bag.",
        "A spill is covered with granules, left for two minutes and then cleared with the scoop.",
    ],
    "Nursing": [
        "Dressings are changed in room four, where the light is best.",
        "The treatment trolley is restocked at the end of each session by the nurse who used it.",
        "Sharps bins are closed when they are three quarters full and are never pressed down.",
        "Blood pressure cuffs are checked against the reference set on {day}.",
        "A child is never weighed or measured without a parent or carer in the room.",
        "Ear syringing is booked in double slots, {n} of them a week at most.",
        "Any needle injury is reported to the practice manager within the hour.",
    ],
    "Cleaning": [
        "Floors in the treatment rooms are mopped after the morning session and again at night.",
        "Colour-coded cloths are used, red for toilets, blue for general areas and yellow for clinical rooms.",
        "Clinical waste is taken to the locked store by the back door, never left in a corridor.",
        "The deep clean of the minor surgery room takes place on {day}.",
        "Hand gel dispensers are checked every morning and refilled before they run dry.",
        "Curtains around the couches are changed every {n} weeks, or at once if they are soiled.",
        "The cleaner signs the sheet on the inside of each door when a room is done.",
    ],
    "Records": [
        "Paper letters are scanned the day they arrive and the originals are shredded after a month.",
        "Nobody opens the record of a relative, a neighbour or a colleague.",
        "Requests for copies of records are passed to the practice manager, who answers within {n} days.",
        "Screens are locked whenever a member of staff leaves the desk, even for a moment.",
        "Summaries for new patients are written on {day}, when the surgery is quieter.",
        "Faxes are no longer accepted, and senders are asked to use the secure mailbox.",
        "A record is never altered after the fact, and corrections are added as a new entry.",
    ],
    "Building": [
        "The heating comes on an hour before opening and is turned down when the last session ends.",
        "Fire doors are kept shut, and nothing is stored on the stairs.",
        "The lift is serviced on {day}, and a notice goes up the day before.",
        "Light bulbs, batteries and fuses are kept in the cupboard under the stairs on the ground floor.",
        "The car park at the back has {n} spaces, and two of them are kept for patients with a blue badge.",
        "The alarm is set by whoever leaves last, and its code is changed when a member of staff moves on.",
        "Deliveries are taken at the side door, and the driver is never left alone in the corridor.",
    ],
    "Emergencies": [
        "The resuscitation bag hangs on the wall outside room two, and its seal is checked each morning.",
        "When the panic button is pressed, every free member of staff goes to the room shown on the panel.",
        "Oxygen cylinders are swapped when the gauge falls into the red, and the empty one is tagged.",
        "Drills are held about {n} times a year, and nobody is warned in advance.",
        "The defibrillator pads are checked on {day}, and the spare set is kept in the same case.",
        "After any collapse in the building, the duty doctor writes the event up the same day.",
        "An ambulance crew is met at the front door and led to the patient by the shortest way.",
    ],
    "Training": [
        "New staff shadow a colleague for the first week and see no patients on their own.",
        "Basic life support is refreshed every year, and the certificates are kept by the practice manager.",
        "The practice closes for training on one afternoon a month, and the phones are switched to the out-of-hours service.",
        "Students sit in on consultations only if the patient has agreed beforehand.",
        "Each member of staff has {n} hours a year for courses of their own choosing.",
        "Significant events are discussed on {day}, without blame and with notes.",
        "Locum doctors are given the short guide, which fits on two sides of paper.",
    ],
    "Staff Room": [
        "The kitchen is shared, and everyone washes up their own cups.",
        "Milk and tea are bought from the kitty, which the receptionists keep.",
        "Leave is requested at least {n} weeks ahead and entered on the wall planner.",
        "Coats and bags go in the lockers, not in the consulting rooms.",
        "The rota for the late session is published on {day} for the following month.",
        "Birthdays are marked with a cake, bought by whoever had the last one.",
        "Anyone who is ill phones the practice manager before seven in the morning.",
    ],
}

CLINIC_NEEDLES = [
    ("Pharmacy", "The code for the controlled drugs cupboard is 4471.",
     "What is the code for the controlled drugs cupboard?", "4471",
     "Which number unlocks the cabinet where the restricted medicines are kept?"),
    ("Building", "The code for the alarm panel is 8260.",
     "What is the code for the alarm panel?", "8260",
     "What do I type in to switch off the burglar system?"),
    ("Records", "The code for the records archive is 3915.",
     "What is the code for the records archive?", "3915",
     "Which digits get me into the room where the old files are stored?"),
    ("Cleaning", "The code for the clinical waste store is 6058.",
     "What is the code for the clinical waste store?", "6058",
     "Which number opens the shed with the medical rubbish?"),
    ("Emergencies", "The duty doctor is reached on extension 214.",
     "On which extension is the duty doctor reached?", "214",
     "Which internal number do I dial for the physician on call?"),
    ("Reception", "The interpreter service is reached on extension 377.",
     "On which extension is the interpreter service reached?", "377",
     "What do I dial to get someone who can translate for a patient?"),
    ("Laboratory", "The courier is reached on extension 502.",
     "On which extension is the courier reached?", "502",
     "Which internal number connects me to the driver who picks up the samples?"),
    ("Building", "The caretaker is reached on extension 139.",
     "On which extension is the caretaker reached?", "139",
     "How do I phone the janitor from my desk?"),
    ("Staff Room", "The practice manager this year is Helga Vinter.",
     "Who is the practice manager this year?", "Vinter",
     "Who runs the administration of the surgery at the moment?"),
    ("Nursing", "The lead nurse this year is Oskar Lindqvist.",
     "Who is the lead nurse this year?", "Lindqvist",
     "Who is the head of the nursing team at present?"),
    ("Pharmacy", "The pharmacist this year is Renata Kovacs.",
     "Who is the pharmacist this year?", "Kovacs",
     "Who dispenses the medicines here at present?"),
    ("Training", "The tutor for the students this year is Dr. Amara Okafor.",
     "Who is the tutor for the students this year?", "Okafor",
     "Which doctor teaches the trainees at present?"),
    ("Pharmacy", "The vaccine fridge has to be defrosted every 60 days.",
     "How often does the vaccine fridge have to be defrosted?", "60 days",
     "After how many days must the ice be cleared from the cooler that holds the immunisations?"),
    ("Emergencies", "The oxygen cylinders have to be inspected every 30 days.",
     "How often do the oxygen cylinders have to be inspected?", "30 days",
     "What is the interval for examining the gas bottles used for breathing support?"),
    ("Building", "The water outlets have to be tested for legionella every 180 days.",
     "How often do the water outlets have to be tested for legionella?", "180 days",
     "How frequently are the taps checked for bacteria?"),
    ("Nursing", "The scales have to be calibrated every 120 days.",
     "How often do the scales have to be calibrated?", "120 days",
     "After how long must the weighing machines be adjusted again?"),
    ("Emergencies", "The spare defibrillator battery is kept in cupboard E-12 of the nurses' station.",
     "In which cupboard is the spare defibrillator battery kept?", "E-12",
     "Where can I find a replacement power pack for the heart-start machine?"),
    ("Reception", "Spare toner cartridges are kept in cupboard B-07 of the back office.",
     "In which cupboard are the spare toner cartridges kept?", "B-07",
     "Where do we store extra ink for the printer?"),
    ("Laboratory", "Spare sample tubes are kept in cupboard F-23 of the phlebotomy room.",
     "In which cupboard are the spare sample tubes kept?", "F-23",
     "Where are the extra vials for blood kept?"),
    ("Cleaning", "Spare mop heads are kept in cupboard H-31 of the laundry room.",
     "In which cupboard are the spare mop heads kept?", "H-31",
     "Where will I find replacement heads for the floor mops?"),
]

CLINIC_HEAD = [
    "Marlow Street Clinic: Handbook for the Staff",
    "",
    "This handbook is given to every new member of staff on the first day. "
    "It is kept short on purpose. Where it says nothing, ask the practice manager.",
    "",
]


def build(n_sections: int, seed: int, head, filler, needles, others):
    """Return the document, the facts that have a section of their own and the other facts."""
    rng = random.Random(seed)
    topics = list(filler)

    # one section per needle, evenly spread, never the first two or the last two sections
    slots = [round(2 + i * (n_sections - 5) / (len(needles) - 1)) for i in range(len(needles))]
    order = list(range(len(needles)))
    rng.shuffle(order)
    needle_at = {slot: needles[i] for slot, i in zip(slots, order)}

    free = [s for s in range(1, n_sections - 1) if s not in needle_at]
    rng.shuffle(free)
    other_at = {}
    for i, d in enumerate(others):
        other_at.setdefault(free[i % len(free)], []).append(d)

    lines = list(head)
    for s in range(n_sections):
        if s in needle_at:
            topic = needle_at[s][0]
        elif s in other_at:
            topic = other_at[s][0][0]
        else:
            topic = topics[s % len(topics)]
        pool = filler[topic][:]
        rng.shuffle(pool)
        sentences = [t.format(n=rng.randrange(3, 60), day=rng.choice(DAYS)) for t in pool[: rng.randrange(4, 7)]]
        extra = [needle_at[s][1]] if s in needle_at else []
        extra += [d[1] for d in other_at.get(s, [])]
        for e in extra:
            sentences.insert(rng.randrange(1, len(sentences)), e)
        lines.append(f"Section {s + 1}. {topic}")
        lines.append(" ".join(sentences))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


HEADER = "# question <TAB> expected answer <TAB> the sentence of the document that holds it\n"


def write_qa(out_dir: pathlib.Path, stem: str, facts):
    exact = "".join(f"{q}\t{a}\t{sent}\n" for _, sent, q, a, _ in facts)
    para = "".join(f"{p}\t{a}\t{sent}\n" for _, sent, _, a, p in facts)
    (out_dir / f"{stem}.tsv").write_text(HEADER + exact, encoding="utf-8")
    (out_dir / f"{stem}_paraphrase.tsv").write_text(HEADER + para, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", type=int, default=46)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()

    doc = build(args.sections, 7, STATION_HEAD, FILLER, NEEDLES, DISTRACTORS)
    (args.out_dir / "needle_doc.txt").write_text(doc, encoding="utf-8")
    write_qa(args.out_dir, "needle_qa", NEEDLES)
    write_qa(args.out_dir, "needle_qa_more", DISTRACTORS)
    print(f"needle_doc.txt: {len(doc)} characters, {len(doc.split())} words, "
          f"{len(NEEDLES)} + {len(DISTRACTORS)} questions")

    doc = build(args.sections, 11, CLINIC_HEAD, CLINIC_FILLER, CLINIC_NEEDLES, [])
    (args.out_dir / "needle2_doc.txt").write_text(doc, encoding="utf-8")
    write_qa(args.out_dir, "needle2_qa", CLINIC_NEEDLES)
    print(f"needle2_doc.txt: {len(doc)} characters, {len(doc.split())} words, {len(CLINIC_NEEDLES)} questions")


if __name__ == "__main__":
    main()
