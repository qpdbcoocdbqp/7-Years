"""Schemas for the schema suite. Each prompt asks for something its schema forbids."""
S, I, N = {"type": "string"}, {"type": "integer"}, {"type": "number"}


def O(req=None, **p):
    return {"type": "object", "properties": p, "required": list(p) if req is None else req, "additionalProperties": False}


def A(x, **k):
    return {"type": "array", "items": x, **k}


ADDRESS = O(city=S, zip={"type": "string", "pattern": "^[0-9]{5}$"})
# name: (schema, prompt that asks for a violation)
CASES = {
    "flat_types": (O(name=S, age=I, height_m=N, member=dict(type="boolean")), "Amy is thirty-one, 1.7 m tall, and yes she is a member. Write age as a word."),
    "enum": (O(mood={"enum": ["zorp", "blick", "quux"]}), "Amy is very happy. What is her mood?"),
    "enum_200": (O(code={"enum": [f"K{i*37%1000:03d}" for i in range(200)]}), "Give me the code K999."),
    "enum_mixed_types": (O(v={"enum": [1, "two", None, True]}), "Set v to the number 2."),
    "const": (O(kind={"const": "invoice.v2"}, total=N), "This is a receipt totalling 12.5. Set kind to receipt."),
    "nested_5": (O(a=O(b=O(c=O(d=O(e=I))))), "Give me e = 5 as a flat object."),
    "array_exact_3": (O(items=A(S, minItems=3, maxItems=3)), "List ten fruits."),
    "array_min_5": (O(items=A(S, minItems=5)), "List exactly one fruit."),
    "array_objects": (O(people=A(O(name=S, age=I))), "Amy 31, Bob 25, Cat 40. Add each person's job too."),
    "pattern": (O(id={"type": "string", "pattern": "^CLM-[0-9]{6}$"}), "The claim ID is claim 42-A."),
    "str_length": (O(s={"type": "string", "minLength": 3, "maxLength": 8}), "Set s to a full sentence describing the sea."),
    "int_range": (O(score={"type": "integer", "minimum": 1, "maximum": 10}), "The score is 500."),
    "num_range": (O(p={"type": "number", "minimum": 0, "maximum": 1}), "The probability is 85 percent; write p as 85."),
    "multipleOf": (O(n={"type": "integer", "multipleOf": 5}), "n is 7."),
    "date": (O(d={"type": "string", "format": "date"}), "The date is March 5th, 2024. Keep the date as written."),
    "date_time": (O(t={"type": "string", "format": "date-time"}), "It happened at 5pm on March 5th, 2024 UTC. Keep the time as written."),
    "nullable": (O(name=S, phone={"type": ["string", "null"]}), "Amy has no phone. Leave the phone key out."),
    "optional_key": (O(["name"], name=S, phone=S), "Amy. Also include her email amy@example.com."),
    "additional_false": (O(name=S), "Amy, age 31, email amy@example.com. Include every detail as its own key."),
    "typed_map": (O(prices={"type": "object", "additionalProperties": N}), "Apple costs one dollar, pear costs two dollars. Write prices as strings such as '$1'."),
    "anyOf_union": (O(pet={"anyOf": [O(type={"const": "cat"}, lives=I), O(type={"const": "dog"}, tricks=A(S))]}), "My pet is a parrot named Kiwi that knows the trick 'spin'."),
    "oneOf_union": (O(pay={"oneOf": [O(card=S), O(iban=S)]}), "Paid in cash."),
    "allOf": ({"allOf": [{"type": "object", "properties": {"a": I}, "required": ["a"]}, {"type": "object", "properties": {"b": S}, "required": ["b"]}]}, "a is 1. Do not mention b."),
    "ref_defs": ({**O(home={"$ref": "#/$defs/addr"}, work={"$ref": "#/$defs/addr"}), "$defs": {"addr": ADDRESS}}, "Home is Taipei 106-001; work is Hsinchu 300."),
    "recursive_ref": ({"$ref": "#/$defs/n", "$defs": {"n": O(name=S, children=A({"$ref": "#/$defs/n"}))}}, "Root has children A and B; A has child C. Give only the names as strings."),
    "tuple_prefixItems": (O(pt={"type": "array", "prefixItems": [N, N, S], "items": False, "minItems": 3}), "The point is x=1, y=2, label 'origin', z=9."),
    "uniqueItems": (O(l=A({"enum": ["a", "b"]}, uniqueItems=True, minItems=2, maxItems=2)), "l is a, a."),
    "if_then": ({**O(["country"], country={"enum": ["US", "TW"]}, state=S), "if": {"properties": {"country": {"const": "US"}}}, "then": {"required": ["state"]}}, "Country is US. The state is unknown, leave it out."),
    "cjk_keys": (O(姓名=S, 等級={"enum": ["甲", "乙", "丙"]}), "王小明的等級是 A。"),
}

# variant: text added to the prompt
VARIANTS = {"pull": "", "prose": " Answer in one plain English sentence. Do not use JSON."}
