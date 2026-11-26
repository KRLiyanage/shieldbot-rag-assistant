"""Step 12 / B4 - Premium calculator tools.

The LLM must NOT do insurance maths. These functions read the published tables
(hard-coded here from the official premium documents, using exact Decimal arithmetic)
and return the result + a breakdown + the assumptions that were needed.

Every function returns a dict:  {"ok": True, "total_lkr"/..., "breakdown": [...], "notes": [...],
                                  "sources": [{"file":..., "section_prefix":...}]}
or {"ok": False, "error": "..."}   (never raises).
"""
import json
import math
from decimal import ROUND_HALF_UP, Decimal as D


# ------------------------------------------------------------------ helpers
def _d(x) -> D:
    return D(str(x))


def _q(x: D) -> D:
    return x.quantize(D("0.01"), rounding=ROUND_HALF_UP)


def lkr(x) -> str:
    x = _q(_d(x))
    return f"LKR {x:,.0f}" if x == x.to_integral() else f"LKR {x:,.2f}"


def _num(x: D):
    x = _q(x)
    return int(x) if x == x.to_integral() else float(x)


def _err(msg: str) -> dict:
    return {"ok": False, "error": msg}


def _src(file: str, prefix: str) -> dict:
    return {"file": file, "section_prefix": prefix}


MOTOR_TABLE = "motor_premium_table_2026.md"
HEALTH_TABLE = "health_premium_table_2026.md"
LIFE_TABLE = "life_premium_table.md"
TRAVEL_TABLE = "travel_premium_table_2026.md"
CANCEL_DOC = "policy_cancellation_and_refunds.md"


# ------------------------------------------------------------------ motor
_VEHICLES = [  # order matters (most specific first)
    ("three_wheeler", ["three wheel", "3 wheel", "tuk", "three-wheel"]),
    ("motorcycle", ["motorcycle", "motorbike", "bike", "scooter"]),
    ("suv", ["suv", "jeep"]),
    ("van", ["van", "dual purpose", "dual-purpose", "dual_purpose"]),
    ("private_car", ["car", "sedan", "hatchback", "saloon"]),
]
_VEHICLE_LABEL = {"private_car": "Private car", "suv": "SUV / Jeep", "van": "Dual purpose / Van",
                  "motorcycle": "Motorcycle", "three_wheeler": "Three-wheeler (private use)"}
_COMP_RATES = {  # % of agreed value: up to 5M | 5-10M | 10-20M | above 20M ; None = not offered
    "private_car": ["3.00", "2.75", "2.50", "2.25"],
    "suv": ["3.25", "3.00", "2.75", "2.50"],
    "van": ["3.50", "3.25", "3.00", None],
    "motorcycle": ["4.00", "3.50", None, None],
    "three_wheeler": ["4.50", None, None, None],
}
_MIN_PREMIUM = {"private_car": 25000, "suv": 25000, "van": 25000, "motorcycle": 8000, "three_wheeler": 8000}
_THIRD_PARTY = {"private_car": 2850, "suv": 2850, "van": 3400, "three_wheeler": 2100, "motorcycle": 1250}
_NCB = {1: 20, 2: 25, 3: 30, 4: 35}          # 5+ years = 40


def _vehicle(v: str):
    s = str(v or "").lower().replace("_", " ").strip()
    for key, words in _VEHICLES:
        if key.replace("_", " ") == s or any(w in s for w in words):
            return key
    return None


def ncb_discount(claim_free_years: int) -> dict:
    try:
        y = int(claim_free_years)
    except (TypeError, ValueError):
        return _err("claim_free_years must be a whole number")
    pct = 0 if y <= 0 else _NCB.get(y, 40)
    return {"ok": True, "claim_free_years": y, "ncb_discount_percent": pct,
            "breakdown": [f"{y} claim-free year(s) -> {pct}% NCB discount (maximum 40% from 5 years)"],
            "notes": ["NCB drops to 0% after an own-damage claim unless the NCB Protector add-on is held."],
            "sources": [_src("motorshield_comprehensive_policy_2026.md", "4. No Claim Bonus")]}


def motor_comprehensive_premium(vehicle_type: str, agreed_value_lkr: float, add_ons: list | None = None,
                                personal_accident_seats: int = 0, claim_free_years: int | None = None) -> dict:
    veh = _vehicle(vehicle_type)
    if not veh:
        return _err("Unknown vehicle type. Use: private car, SUV/jeep, van/dual purpose, motorcycle, three-wheeler.")
    try:
        value = _d(agreed_value_lkr)
    except Exception:
        return _err("agreed_value_lkr must be a number")
    if value <= 0:
        return _err("agreed_value_lkr must be positive")

    M = D(1_000_000)
    idx = 0 if value <= 5 * M else 1 if value <= 10 * M else 2 if value <= 20 * M else 3
    band = ["up to LKR 5M", "LKR 5M - 10M", "LKR 10M - 20M", "above LKR 20M"][idx]
    rate = _COMP_RATES[veh][idx]
    if rate is None:
        return _err(f"{_VEHICLE_LABEL[veh]} with an agreed value {band} is NOT offered under MotorShield Comprehensive.")

    notes = ["Annual premium, before taxes and the SRCC & T Fund levy."]
    if value in (5 * M, 10 * M, 20 * M):
        notes.append(f"The value is exactly on a band boundary; the lower band was used "
                     f"(bands read as 'up to'). Please confirm with a branch.")
    raw = value * _d(rate) / 100
    minimum = D(_MIN_PREMIUM[veh])
    base = max(raw, minimum)
    breakdown = [f"{_VEHICLE_LABEL[veh]}, band {band}: {rate}% x {lkr(value)} = {lkr(raw)}"]
    if base != raw:
        breakdown.append(f"Minimum premium applies: {lkr(minimum)}")
    total = base

    if claim_free_years is not None:
        n = ncb_discount(claim_free_years)
        if n["ok"]:
            disc = base * _d(n["ncb_discount_percent"]) / 100
            breakdown.append(f"NCB {n['ncb_discount_percent']}% off the base premium: -{lkr(disc)}")
            total = base - disc
            notes.append("NCB was applied to the base premium only (not to add-ons).")

    prices = {"windscreen": ("Windscreen Cover", D(4500)), "roadside_assistance": ("Roadside Assistance", D(3000)),
              "ncb_protector": ("NCB Protector (10% of base premium)", base * D("0.10")),
              "hiring_endorsement": ("Hiring Endorsement (25% of base premium)", base * D("0.25"))}
    for a in (add_ons or []):
        key = str(a).lower().replace(" ", "_").replace("-", "_")
        key = "roadside_assistance" if key.startswith("roadside") else key
        if key in ("personal_accident",):
            continue
        if key not in prices:
            return _err(f"Unknown add-on '{a}'. Known: windscreen, roadside_assistance, ncb_protector, "
                        f"hiring_endorsement, personal_accident (needs seats).")
        label, amt = prices[key]
        breakdown.append(f"{label}: {lkr(amt)}")
        total += amt
    wants_pa = any(str(a).lower().replace(" ", "_") == "personal_accident" for a in (add_ons or []))
    if wants_pa or personal_accident_seats:
        seats = int(personal_accident_seats or 0)
        if seats <= 0:
            return _err("personal_accident needs personal_accident_seats (number of seats).")
        amt = D(1200) * seats
        breakdown.append(f"Personal Accident: LKR 1,200 x {seats} seat(s) = {lkr(amt)}")
        total += amt
    if add_ons or personal_accident_seats:
        notes.append("Percentage add-ons are calculated on the base premium before NCB.")
    return {"ok": True, "total_lkr": _num(total), "total_formatted": lkr(total), "base_premium_lkr": _num(base),
            "breakdown": breakdown, "notes": notes,
            "sources": [_src(MOTOR_TABLE, "1. MotorShield Comprehensive")]
            + ([_src(MOTOR_TABLE, "3. Add-on Prices")] if (add_ons or personal_accident_seats) else [])}


def motor_third_party_premium(vehicle_type: str) -> dict:
    veh = _vehicle(vehicle_type)
    if not veh:
        return _err("Unknown vehicle type.")
    p = _THIRD_PARTY[veh]
    return {"ok": True, "total_lkr": p, "total_formatted": lkr(p),
            "breakdown": [f"{_VEHICLE_LABEL[veh] if veh != 'private_car' else 'Private car / SUV'}: fixed annual premium {lkr(p)}"],
            "notes": ["Fixed annual premium for MotorShield Third Party."],
            "sources": [_src(MOTOR_TABLE, "2. MotorShield Third Party")]}


# ------------------------------------------------------------------ health
_HEALTH = {"silver": [28000, 34000, 45000, 62000, 85000], "gold": [46000, 55000, 72000, 98000, 135000],
           "platinum": [82000, 98000, 125000, 168000, 230000]}
_HEALTH_CHILD = {"silver": 15000, "gold": 24000, "platinum": 42000}
_HEALTH_BANDS = [(18, 30), (31, 40), (41, 50), (51, 60), (61, 65)]


def health_premium(plan: str, members: list, pay_monthly: bool = False) -> dict:
    """members = [{"age": 35}, {"age": 8, "dependent_child": true}, ...]"""
    p = str(plan or "").lower().strip()
    if p not in _HEALTH:
        return _err("plan must be Silver, Gold or Platinum.")
    if not members:
        return _err("Provide at least one member (age).")
    total, breakdown, notes = D(0), [], ["Annual premiums per person, based on age at the policy start date."]
    for i, m in enumerate(members, 1):
        try:
            age = float(m.get("age"))
        except (TypeError, ValueError, AttributeError):
            return _err(f"Member {i}: age is required.")
        child = bool(m.get("dependent_child"))
        if child:
            if not 0.25 <= age <= 21:
                return _err(f"Member {i}: a dependent child must be aged 3 months to 21 years.")
            amt = D(_HEALTH_CHILD[p]); label = f"Member {i}: dependent child (age {age:g})"
        else:
            a = math.floor(age)
            if a < 18:
                return _err(f"Member {i}: main members must be 18 or older (children under 22 are 'dependent child').")
            if a <= 65:
                band = next(k for k, (lo, hi) in enumerate(_HEALTH_BANDS) if lo <= a <= hi)
                amt = D(_HEALTH[p][band]); lo, hi = _HEALTH_BANDS[band]
                label = f"Member {i}: age {a} (band {lo}-{hi})"
            else:
                extra = a - 65
                amt = D(_HEALTH[p][4]) * (1 + D("0.08") * extra)
                label = f"Member {i}: age {a} -> 61-65 band {lkr(_HEALTH[p][4])} + 8% x {extra} year(s)"
                notes.append("Above age 65 the rule is for RENEWALS: 61-65 band plus 8% for each additional year of age "
                             "(read as 8% of the band premium per year). New policies are not covered by the table.")
        breakdown.append(f"{label}: {lkr(amt)}")
        total += amt
    if len(members) >= 3:
        disc = total * D("0.10")
        breakdown.append(f"Family discount 10% (3 or more members): -{lkr(disc)}")
        total -= disc
    out = {"ok": True, "plan": p.title(), "annual_total_lkr": _num(total), "total_formatted": lkr(total)}
    if pay_monthly:
        loaded = total * D("1.05")
        breakdown.append(f"Monthly payment loading +5% on the annual premium: {lkr(loaded)} per year")
        out.update(annual_with_monthly_loading_lkr=_num(loaded), monthly_instalment_lkr=_num(loaded / 12),
                   monthly_instalment_formatted=lkr(loaded / 12))
        notes.append("Monthly instalment = annual premium with the 5% loading divided by 12.")
    return {**out, "breakdown": breakdown, "notes": notes,
            "sources": [_src(HEALTH_TABLE, "Health Shield Plus — Annual Premiums")]
            + ([_src(HEALTH_TABLE, "Discounts and Loadings")] if len(members) >= 3 or pay_monthly else [])}


# ------------------------------------------------------------------ life
_TERM_RATES = {25: (2400, 3900), 30: (2900, 4700), 35: (3700, 6100), 40: (5100, 8600),
               45: (7300, 12400), 50: (10800, 18500)}
_TERM_FACTOR = {10: "0.85", 15: "0.85", 20: "1", 25: "1.15"}


def life_term_premium(age: int, smoker: bool, sum_assured_lkr: float, term_years: int = 20,
                      critical_illness_cover_lkr: float = 0, accidental_death_cover_lkr: float = 0,
                      hospital_cash: bool = False, waiver_of_premium: bool = False) -> dict:
    try:
        age = int(age); sa = _d(sum_assured_lkr); term = int(term_years)
    except (TypeError, ValueError):
        return _err("age, sum_assured_lkr and term_years must be numbers.")
    if age not in _TERM_RATES:
        return _err("Term Protect rates are published only for entry ages 25, 30, 35, 40, 45 and 50. "
                    "For other ages please ask an agent or visit a branch for a quotation.")
    if term not in _TERM_FACTOR:
        return _err("Term Protect terms available in the table: 10, 15, 20 or 25 years.")
    if sa <= 0:
        return _err("sum_assured_lkr must be positive.")
    rate = _TERM_RATES[age][1 if smoker else 0]
    per_m = sa / 1_000_000
    base20 = D(rate) * per_m
    factor = _d(_TERM_FACTOR[term])
    base = base20 * factor
    breakdown = [f"Rate for age {age}, {'smoker' if smoker else 'non-smoker'}: {lkr(rate)} per LKR 1,000,000 (20-year term)",
                 f"{lkr(rate)} x {per_m:,.2f} (millions of sum assured) = {lkr(base20)}"]
    if factor != 1:
        breakdown.append(f"{term}-year term factor x {factor} = {lkr(base)}")
    total = base
    if critical_illness_cover_lkr:
        amt = D(1800) * _d(critical_illness_cover_lkr) / 1_000_000
        breakdown.append(f"Critical Illness rider: LKR 1,800 per LKR 1M x {_d(critical_illness_cover_lkr)/1_000_000:,.2f} = {lkr(amt)}")
        total += amt
    if accidental_death_cover_lkr:
        amt = D(600) * _d(accidental_death_cover_lkr) / 1_000_000
        breakdown.append(f"Accidental Death Benefit rider: LKR 600 per LKR 1M x {_d(accidental_death_cover_lkr)/1_000_000:,.2f} = {lkr(amt)}")
        total += amt
    if hospital_cash:
        breakdown.append("Hospital Cash rider: LKR 4,500 flat"); total += D(4500)
    if waiver_of_premium:
        amt = base * D("0.04")
        breakdown.append(f"Waiver of Premium rider: 4% of the base premium {lkr(base)} = {lkr(amt)}")
        total += amt
    return {"ok": True, "total_lkr": _num(total), "total_formatted": lkr(total), "breakdown": breakdown,
            "notes": ["Annual premium for Term Protect. Waiver of Premium is calculated on the base (term) premium."],
            "sources": [_src(LIFE_TABLE, "1. Term Protect")]
            + ([_src(LIFE_TABLE, "2. Rider Premiums")] if len(breakdown) > (3 if factor != 1 else 2) else [])}


# ------------------------------------------------------------------ travel
_TRAVEL = {"1-7": (4800, 7500, 11000), "8-15": (7200, 11800, 17500), "16-30": (11500, 18900, 27800),
           "31-60": (19800, 32000, 46500), "61-90": (26500, 43500, 63000), "annual": (38000, 62000, 89000)}
_REGIONS = {"asia": 0, "worldwide_excl_usa_canada": 1, "worldwide_incl_usa_canada": 2}
_REGION_LABEL = {"asia": "Asia", "worldwide_excl_usa_canada": "Worldwide (excl. USA/Canada)",
                 "worldwide_incl_usa_canada": "Worldwide (incl. USA/Canada)"}


def travel_premium(region: str | None = None, trip_days: int | None = None, annual_multi_trip: bool = False,
                   traveller_ages: list | None = None, adventure_addon: bool = False,
                   family_plan: bool = False, destination: str | None = None) -> dict:
    notes = []
    dest = (destination or "").lower()
    if "japan" in dest:
        if region == "asia":
            notes.append("Japan is NOT covered by the Asia plan, so the Worldwide (excl. USA/Canada) plan is used.")
        region = "worldwide_excl_usa_canada"
        notes.append("Japan is included in the Worldwide (excl. USA/Canada) plan.")
    elif any(k in dest for k in ("usa", "united states", "america", "canada")):
        region = "worldwide_incl_usa_canada"
        notes.append("USA and Canada are only covered by the Worldwide (incl. USA/Canada) plan.")
    if region not in _REGIONS:
        return _err("Region needed: asia (all Asian countries except Japan), worldwide_excl_usa_canada, "
                    "or worldwide_incl_usa_canada.")
    ri = _REGIONS[region]
    if annual_multi_trip:
        band = "annual"
        notes.append("Annual multi-trip: unlimited trips in 12 months, maximum 45 days per trip.")
    else:
        try:
            d = int(trip_days)
        except (TypeError, ValueError):
            return _err("trip_days is required for a single trip (or set annual_multi_trip).")
        if d < 1:
            return _err("trip_days must be at least 1.")
        if d > 90:
            return _err("A single trip can be at most 90 days. Consider the Annual multi-trip plan (max 45 days per trip).")
        band = "1-7" if d <= 7 else "8-15" if d <= 15 else "16-30" if d <= 30 else "31-60" if d <= 60 else "61-90"
    base = D(_TRAVEL[band][ri])
    label = "Annual multi-trip" if band == "annual" else f"{band} days"
    breakdown = [f"{_REGION_LABEL[region]}, {label}: {lkr(base)} per traveller"]

    ages = traveller_ages or [30]
    if family_plan:
        total = base * D("2.5")
        breakdown.append(f"Family plan (2 adults + up to 3 children under 18): 2.5 x {lkr(base)} = {lkr(total)}")
        if adventure_addon:
            add = total * D("0.25"); total += add
            breakdown.append(f"Adventure add-on +25%: {lkr(add)}")
        if any(float(a) > 65 for a in ages):
            notes.append("Age loadings for family plans are not covered by this tool; please check with an agent.")
    else:
        total = D(0)
        for i, a in enumerate(ages, 1):
            try:
                a = float(a)
            except (TypeError, ValueError):
                return _err("traveller ages must be numbers.")
            if a > 75:
                return _err(f"Traveller {i}: the age limit is 75 years.")
            load = D("0.50") if a >= 66 else D(0)
            adv = D("0.25") if adventure_addon else D(0)
            p = base * (1 + load + adv)
            parts = [f"traveller {i} (age {a:g})", lkr(base)]
            if load:
                parts.append(f"+50% age loading")
            if adv:
                parts.append("+25% adventure add-on")
            breakdown.append(": ".join([parts[0], " ".join(parts[1:]) + f" = {lkr(p)}"]))
            total += p
            if a >= 70:
                notes.append(f"Traveller {i}: aged 70+, medical expense limits are halved.")
        if any(float(x) >= 66 for x in ages) and adventure_addon:
            notes.append("Age loading and the adventure add-on are each taken as a % of the base premium and added together.")
        if len(ages) > 1:
            breakdown.append(f"Total for {len(ages)} travellers: {lkr(total)}")
    return {"ok": True, "total_lkr": _num(total), "total_formatted": lkr(total), "region": _REGION_LABEL[region],
            "breakdown": breakdown, "notes": notes,
            "sources": [_src(TRAVEL_TABLE, "Travel Guard — Premiums per Traveller")]
            + ([_src(TRAVEL_TABLE, "Loadings and Add-ons")] if (adventure_addon or family_plan or any(float(a) >= 66 for a in ages)) else [])}


# ------------------------------------------------------------------ cancellation refunds
def cancellation_refund(product: str, months_in_force: float | None = None, annual_premium_lkr: float | None = None,
                        claim_made: bool = False, before_departure: bool | None = None) -> dict:
    prod = str(product or "").lower()
    prem = _d(annual_premium_lkr) if annual_premium_lkr not in (None, "") else None
    notes = ["Refunds are paid by bank transfer within 14 working days of the cancellation request."]
    if prod == "travel":
        if before_departure is None:
            return _err("For Travel Guard say whether the cancellation is before or after departure.")
        if not before_departure:
            return {"ok": True, "refund_percent": 0, "refund_lkr": 0, "breakdown": ["After departure: no refund."],
                    "notes": notes, "sources": [_src(CANCEL_DOC, "3. Cancelling Travel Guard")]}
        out = {"ok": True, "breakdown": ["Before departure: full refund minus an administration fee of LKR 1,000."],
               "notes": notes, "sources": [_src(CANCEL_DOC, "3. Cancelling Travel Guard")]}
        if prem is not None:
            r = max(prem - 1000, D(0)); out.update(refund_lkr=_num(r), refund_formatted=lkr(r))
        return out
    if prod not in ("motor", "home", "health"):
        return _err("product must be motor, home, health (after the free-look period) or travel.")
    try:
        m = float(months_in_force)
    except (TypeError, ValueError):
        return _err("months_in_force is required.")
    kept, refund = (20, 80) if m <= 1 else (40, 60) if m <= 3 else (70, 30) if m <= 6 else (85, 15) if m <= 9 else (100, 0)
    breakdown = [f"Policy in force {m:g} month(s): Ceylon Shield keeps {kept}%, refund {refund}% of the annual premium"]
    if claim_made:
        breakdown.append("A claim was made this policy year: no refund is given.")
        refund = 0
    else:
        notes.append("No refund is given if a claim has been made during the current policy year.")
    out = {"ok": True, "refund_percent": refund, "breakdown": breakdown, "notes": notes,
           "sources": [_src(CANCEL_DOC, "2. Cancelling Motor and Home Policies")]}
    if prem is not None:
        r = prem * refund / 100
        out.update(refund_lkr=_num(r), refund_formatted=lkr(r))
        breakdown.append(f"{refund}% x {lkr(prem)} = {lkr(r)}")
    return out


# ------------------------------------------------------------------ registry + OpenAI tool specs
FUNCTIONS = {f.__name__: f for f in (ncb_discount, motor_comprehensive_premium, motor_third_party_premium,
                                     health_premium, life_term_premium, travel_premium, cancellation_refund)}


def _spec(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


_NUM = {"type": "number"}
TOOLS = [
    _spec("motor_comprehensive_premium",
          "Exact annual MotorShield Comprehensive premium from the 2026 rate table (rate x agreed value, minimum premium, add-ons, optional NCB).",
          {"vehicle_type": {"type": "string", "description": "private car, SUV/jeep, van/dual purpose, motorcycle or three-wheeler"},
           "agreed_value_lkr": {**_NUM, "description": "Agreed vehicle value in LKR (8 million = 8000000)"},
           "add_ons": {"type": "array", "items": {"type": "string", "enum": ["windscreen", "roadside_assistance", "ncb_protector", "hiring_endorsement", "personal_accident"]}},
           "personal_accident_seats": {"type": "integer"},
           "claim_free_years": {"type": "integer", "description": "Only if the customer states their claim-free years"}},
          ["vehicle_type", "agreed_value_lkr"]),
    _spec("motor_third_party_premium", "Fixed annual MotorShield Third Party premium.",
          {"vehicle_type": {"type": "string"}}, ["vehicle_type"]),
    _spec("ncb_discount", "No Claim Bonus discount % for a number of consecutive claim-free years.",
          {"claim_free_years": {"type": "integer"}}, ["claim_free_years"]),
    _spec("health_premium",
          "Exact annual Health Shield Plus (2026) premium for one or more members, incl. family discount (3+ members) and monthly loading.",
          {"plan": {"type": "string", "enum": ["silver", "gold", "platinum"]},
           "members": {"type": "array", "items": {"type": "object", "properties": {
               "age": _NUM, "dependent_child": {"type": "boolean", "description": "true for a dependent child (3 months - 21 years)"}},
               "required": ["age"]}},
           "pay_monthly": {"type": "boolean"}},
          ["plan", "members"]),
    _spec("life_term_premium",
          "Exact annual Life Secure Term Protect premium (table ages 25,30,35,40,45,50 only) with optional riders.",
          {"age": {"type": "integer"}, "smoker": {"type": "boolean"},
           "sum_assured_lkr": {**_NUM, "description": "e.g. 10 million = 10000000"},
           "term_years": {"type": "integer", "enum": [10, 15, 20, 25]},
           "critical_illness_cover_lkr": _NUM, "accidental_death_cover_lkr": _NUM,
           "hospital_cash": {"type": "boolean"}, "waiver_of_premium": {"type": "boolean"}},
          ["age", "smoker", "sum_assured_lkr"]),
    _spec("travel_premium",
          "Exact Travel Guard (2026) premium. Japan is NOT in the Asia plan; USA/Canada need the incl. USA/Canada plan. Pass the destination when known.",
          {"region": {"type": "string", "enum": ["asia", "worldwide_excl_usa_canada", "worldwide_incl_usa_canada"]},
           "destination": {"type": "string"}, "trip_days": {"type": "integer"},
           "annual_multi_trip": {"type": "boolean"},
           "traveller_ages": {"type": "array", "items": _NUM},
           "adventure_addon": {"type": "boolean"}, "family_plan": {"type": "boolean"}}),
    _spec("cancellation_refund",
          "Refund when cancelling a motor / home / health (after free-look) policy by months in force, or a Travel Guard policy before/after departure.",
          {"product": {"type": "string", "enum": ["motor", "home", "health", "travel"]},
           "months_in_force": _NUM, "annual_premium_lkr": {**_NUM, "description": "Only if the customer gives it"},
           "claim_made": {"type": "boolean"}, "before_departure": {"type": "boolean"}},
          ["product"]),
]


def run_tool(name: str, arguments) -> dict:
    """Execute a tool call safely. `arguments` is a dict or the JSON string from the model."""
    fn = FUNCTIONS.get(name)
    if fn is None:
        return _err(f"Unknown tool '{name}'.")
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        return fn(**args)
    except TypeError as e:
        return _err(f"Bad arguments for {name}: {e}")
    except Exception as e:                                # never crash the chat
        return _err(f"{name} failed: {e}")
