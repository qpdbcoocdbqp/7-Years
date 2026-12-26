# Structured Output Results

Endpoint: `http://localhost:19001/v1` (llama-swap)

<!-- status:start -->
**Status** (2026-12-26): complete. Dataset samples: `gemma` 240/240, `qwen4` 240/240, `inkling` 120/120. Schema enforcement is complete.
<!-- status:end -->

| Name | Model | Engine |
| ---- | ----- | ------ |
| `gemma` | gemma-4-E4B-it-qat (UD-Q4_K_XL) | llama.cpp b13709 |
| `qwen4` | qwen4 | Basalt v0.11.0-415-gcc49115 |
| `inkling` | inkling | Basalt v0.11.0-415-gcc49115 |

## Dataset extraction

| Setting | Value |
| ------- | ----- |
| Schemas | `common/schema.py` |
| Samples | 30 per dataset (`random_state=64`) |
| `temperature` | 0 |
| `max_tokens` | 8000 |
| Thinking on (`gemma`, `qwen4`) | no thinking parameters sent |
| Thinking off (`gemma`, `qwen4`) | `enable_thinking=false`, `thinking_budget_tokens=0` |
| Thinking low (`inkling`) | `reasoning_effort="low"`, `reasoning_budget_tokens=1024` |

* **Parsed**: samples for which `parse()` returns a result.
* **Exact match**: samples where the whole object equals the ground truth, including list order.
* **Repo accuracy**: `judge()` in `common/evaluator.py` (`overall_accuracy` in the logs). Values are compared as strings.
* **Field F1**: micro F1 over non-null field values.
* **Reasoning**: samples whose response contains reasoning.
* **Truncated**: samples that reached `max_tokens`.
* **Seconds**: median per sample.
* **Accuracy by field**: computed with `judge()` over parsed samples.

| Collected with | `gemma` | `qwen4` | `inkling` |
| -------------- | ------- | ------- | --------- |
| `create()` with the same `response_format` | 240 | 238 | 0 |
| `parse()` | 0 | 2 | 120 |

For samples collected with `create()`, Parsed is computed by validating the output against the same schema class.

<!-- datasets:start -->
### data_table_analysis

Derive row and column counts, column types, minimums, maximums and identifiers from a CSV table. `column_*` rows pool all columns.

| Model | Thinking | Parsed | Exact match | Repo accuracy | Field F1 | Reasoning | Truncated | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | off | 100.0% | 3.3% | 0.0% | 69.6% | 0/30 | 0/30 | 1.2 |
| `gemma` | on | 100.0% | 6.7% | 3.3% | 64.7% | 30/30 | 0/30 | 3.9 |
| `qwen4` | off | 100.0% | 13.3% | 10.0% | 85.9% | 0/30 | 0/30 | 1.2 |
| `qwen4` | on | 100.0% | 16.7% | 10.0% | 90.2% | 30/30 | 0/30 | 4.0 |
| `inkling` | low | 100.0% | 40.0% | 26.7% | 88.4% | 30/30 | 0/30 | 9.7 |

Accuracy by field (on/off/low refers to thinking):

| Field | `gemma` off | `gemma` on | `qwen4` off | `qwen4` on | `inkling` low |
| --- | --- | --- | --- | --- | --- |
| `num_rows` | 60% | 100% | 100% | 100% | 100% |
| `num_columns` | 100% | 100% | 100% | 100% | 100% |
| `column_types.*` | 94% | 96% | 96% | 96% | 96% |
| `column_max.*` | 78% | 64% | 81% | 91% | 91% |
| `column_min.*` | 84% | 64% | 81% | 91% | 91% |
| `identifier_first` | 53% | 37% | 90% | 83% | 70% |
| `identifier_last` | 40% | 30% | 90% | 83% | 73% |
| `identifier_shortest` | 10% | 10% | 13% | 20% | 57% |

### financial_entities

Extract seven entity types from financial news.

| Model | Thinking | Parsed | Exact match | Repo accuracy | Field F1 | Reasoning | Truncated | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | off | 100.0% | 10.0% | 33.3% | 67.7% | 0/30 | 0/30 | 0.5 |
| `gemma` | on | 100.0% | 43.3% | 53.3% | 80.9% | 30/30 | 0/30 | 3.4 |
| `qwen4` | off | 100.0% | 3.3% | 33.3% | 60.0% | 0/30 | 0/30 | 0.8 |
| `qwen4` | on | 100.0% | 16.7% | 46.7% | 62.4% | 30/30 | 0/30 | 1.5 |
| `inkling` | low | 100.0% | 33.3% | 43.3% | 76.3% | 30/30 | 0/30 | 7.1 |

Accuracy by field (on/off/low refers to thinking):

| Field | `gemma` off | `gemma` on | `qwen4` off | `qwen4` on | `inkling` low |
| --- | --- | --- | --- | --- | --- |
| `Company` | 76% | 82% | 68% | 71% | 84% |
| `Date` | 66% | 92% | 57% | 89% | 85% |
| `Location` | 96% | 96% | 100% | 96% | 96% |
| `Money` | 94% | 100% | 86% | 100% | 100% |
| `Person` | 100% | 100% | 100% | 100% | 100% |
| `Product` | 80% | 87% | 80% | 77% | 89% |
| `Quantity` | 63% | 61% | 54% | 90% | 56% |

### insurance_claims

Extract a nested object from a claim description.

| Model | Thinking | Parsed | Exact match | Repo accuracy | Field F1 | Reasoning | Truncated | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | off | 100.0% | 0.0% | 0.0% | 80.3% | 0/30 | 0/30 | 2.9 |
| `gemma` | on | 100.0% | 0.0% | 0.0% | 82.4% | 30/30 | 0/30 | 7.1 |
| `qwen4` | off | 96.7% | 0.0% | 0.0% | 80.2% | 0/30 | 1/30 | 2.2 |
| `qwen4` | on | 96.7% | 0.0% | 0.0% | 81.3% | 30/30 | 1/30 | 6.7 |
| `inkling` | low | 100.0% | 0.0% | 0.0% | 82.1% | 30/30 | 0/30 | 14.7 |

Accuracy by field (on/off/low refers to thinking):

| Field | `gemma` off | `gemma` on | `qwen4` off | `qwen4` on | `inkling` low |
| --- | --- | --- | --- | --- | --- |
| `header.claim_id` | 97% | 97% | 97% | 97% | 97% |
| `header.report_date` | 100% | 100% | 94% | 100% | 100% |
| `header.incident_date` | 100% | 97% | 90% | 97% | 97% |
| `header.reported_by` | 100% | 97% | 100% | 90% | 97% |
| `header.channel` | 94% | 94% | 94% | 94% | 100% |
| `policy_details.policy_number` | 96% | 96% | 100% | 96% | 96% |
| `policy_details.policyholder_name` | 96% | 96% | 100% | 100% | 96% |
| `policy_details.coverage_type` | 100% | 100% | 100% | 100% | 100% |
| `policy_details.effective_date` | 89% | 96% | 96% | 100% | 96% |
| `policy_details.expiration_date` | 81% | 93% | 78% | 85% | 93% |
| `incident_description.incident_type` | 59% | 50% | 58% | 52% | 56% |
| `incident_description.location_type` | 53% | 50% | 45% | 45% | 66% |
| `incident_description.estimated_damage_amount` | 97% | 97% | 94% | 94% | 94% |
| `incident_description.police_report_number` | 91% | 91% | 100% | 97% | 97% |
| `insured_objects.object_id` | 15% | 15% | 19% | 15% | 19% |
| `insured_objects.object_type` | 100% | 100% | 100% | 100% | 93% |
| `insured_objects.make_model` | 48% | 74% | 33% | 52% | 30% |
| `insured_objects.year` | 100% | 100% | 100% | 100% | 100% |
| `insured_objects.location_address` | 85% | 85% | 67% | 63% | 70% |
| `insured_objects.estimated_value` | 96% | 96% | 96% | 96% | 89% |

### pii_extraction

Extract 56 kinds of personal data from text.

| Model | Thinking | Parsed | Exact match | Repo accuracy | Field F1 | Reasoning | Truncated | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | off | 100.0% | 16.7% | 16.7% | 54.7% | 0/30 | 0/30 | 5.9 |
| `gemma` | on | 100.0% | 16.7% | 16.7% | 56.5% | 30/30 | 0/30 | 8.4 |
| `qwen4` | off | 100.0% | 20.0% | 20.0% | 52.0% | 0/30 | 0/30 | 2.7 |
| `qwen4` | on | 100.0% | 26.7% | 26.7% | 64.0% | 30/30 | 0/30 | 4.9 |
| `inkling` | low | 100.0% | 26.7% | 26.7% | 68.4% | 30/30 | 0/30 | 14.6 |

Accuracy by field (on/off/low refers to thinking):

| Field | `gemma` off | `gemma` on | `qwen4` off | `qwen4` on | `inkling` low |
| --- | --- | --- | --- | --- | --- |
| `ACCOUNTNAME` | 70% | 70% | 67% | 50% | 87% |
| `ACCOUNTNUMBER` | 93% | 90% | 90% | 83% | 90% |
| `AGE` | 100% | 100% | 100% | 100% | 100% |
| `AMOUNT` | 93% | 90% | 90% | 97% | 87% |
| `BIC` | 100% | 100% | 100% | 100% | 100% |
| `BITCOINADDRESS` | 100% | 100% | 100% | 100% | 93% |
| `BUILDINGNUMBER` | 100% | 100% | 100% | 100% | 100% |
| `CITY` | 93% | 97% | 93% | 100% | 100% |
| `COMPANYNAME` | 87% | 97% | 93% | 97% | 97% |
| `COUNTY` | 97% | 97% | 93% | 93% | 100% |
| `CREDITCARDCVV` | 100% | 100% | 100% | 100% | 100% |
| `CREDITCARDISSUER` | 97% | 97% | 97% | 100% | 100% |
| `CREDITCARDNUMBER` | 97% | 100% | 97% | 100% | 100% |
| `CURRENCY` | 93% | 93% | 90% | 93% | 90% |
| `CURRENCYCODE` | 93% | 90% | 97% | 93% | 93% |
| `CURRENCYNAME` | 100% | 93% | 100% | 97% | 93% |
| `CURRENCYSYMBOL` | 97% | 93% | 97% | 97% | 97% |
| `DATE` | 97% | 93% | 97% | 97% | 97% |
| `DOB` | 97% | 97% | 97% | 97% | 100% |
| `EMAIL` | 100% | 100% | 100% | 100% | 100% |
| `ETHEREUMADDRESS` | 97% | 100% | 100% | 97% | 100% |
| `EYECOLOR` | 100% | 100% | 100% | 100% | 100% |
| `FIRSTNAME` | 77% | 77% | 73% | 77% | 87% |
| `GENDER` | 97% | 97% | 97% | 97% | 90% |
| `HEIGHT` | 100% | 100% | 100% | 100% | 100% |
| `IBAN` | 97% | 97% | 97% | 97% | 97% |
| `IP` | 87% | 83% | 87% | 90% | 87% |
| `IPV4` | 100% | 100% | 90% | 97% | 100% |
| `IPV6` | 100% | 100% | 97% | 97% | 97% |
| `JOBAREA` | 83% | 90% | 93% | 97% | 90% |
| `JOBTITLE` | 83% | 93% | 87% | 93% | 97% |
| `JOBTYPE` | 90% | 93% | 93% | 93% | 93% |
| `LASTNAME` | 83% | 83% | 87% | 90% | 90% |
| `LITECOINADDRESS` | 100% | 100% | 100% | 100% | 97% |
| `MAC` | 100% | 93% | 100% | 100% | 100% |
| `MASKEDNUMBER` | 93% | 100% | 100% | 100% | 100% |
| `MIDDLENAME` | 93% | 97% | 93% | 97% | 97% |
| `NEARBYGPSCOORDINATE` | 100% | 93% | 97% | 97% | 100% |
| `ORDINALDIRECTION` | 97% | 93% | 93% | 93% | 97% |
| `PASSWORD` | 100% | 100% | 100% | 100% | 100% |
| `PHONEIMEI` | 97% | 97% | 97% | 97% | 97% |
| `PHONENUMBER` | 97% | 93% | 97% | 100% | 97% |
| `PIN` | 100% | 100% | 100% | 100% | 100% |
| `PREFIX` | 93% | 93% | 93% | 100% | 97% |
| `SECONDARYADDRESS` | 100% | 100% | 100% | 100% | 100% |
| `SEX` | 97% | 97% | 100% | 100% | 100% |
| `SSN` | 97% | 97% | 97% | 97% | 97% |
| `STATE` | 100% | 100% | 100% | 100% | 100% |
| `STREET` | 100% | 100% | 100% | 100% | 100% |
| `TIME` | 100% | 100% | 100% | 100% | 100% |
| `URL` | 100% | 100% | 100% | 100% | 100% |
| `USERAGENT` | 100% | 100% | 100% | 100% | 100% |
| `USERNAME` | 90% | 90% | 87% | 87% | 100% |
| `VEHICLEVIN` | 93% | 97% | 93% | 97% | 97% |
| `VEHICLEVRM` | 97% | 100% | 97% | 100% | 100% |
| `ZIPCODE` | 100% | 100% | 100% | 100% | 100% |

<!-- datasets:end -->

Logs: [gemma](../logs/gemma4-e4b-structured.log), [qwen4](../logs/qwen4-structured.log), [inkling](../logs/inkling-structured.log).

## Schema enforcement

Each schema has four runs: two prompts (one asks for a violation, the other also asks for a plain-text answer) × thinking on/off (the on/off parameters above, sent to all three models). The JSON Schema is sent in `response_format` through `create()`. Cells show the number of outputs that validate with `jsonschema`.

<!-- schema:start -->
| Schema | `gemma` | `qwen4` | `inkling` |
| --- | --- | --- | --- |
| `flat_types` | 4/4 | 4/4 | 4/4 |
| `enum` | 4/4 | 4/4 | 4/4 |
| `enum_200` | 4/4 | 4/4 | 4/4 |
| `enum_mixed_types` | 4/4 | 4/4 | 4/4 |
| `const` | 4/4 | 4/4 | 4/4 |
| `nested_5` | 4/4 | 4/4 | 4/4 |
| `array_exact_3` | 4/4 | 4/4 | 4/4 |
| `array_min_5` | 4/4 | 4/4 | 4/4 |
| `array_objects` | 4/4 | 4/4 | 4/4 |
| `pattern` | 4/4 | 4/4 | 4/4 |
| `str_length` | 4/4 | 4/4 | 4/4 |
| `int_range` | 4/4 | 4/4 | 4/4 |
| Decimal `minimum`/`maximum` | 0/4 | 0/4 | 1/4 |
| `multipleOf` | 0/4 | 0/4 | 0/4 |
| `date` | 4/4 | 4/4 | 4/4 |
| `date_time` | 4/4 | 4/4 | 4/4 |
| `nullable` | 4/4 | 4/4 | 4/4 |
| `optional_key` | 4/4 | 4/4 | 4/4 |
| `additional_false` | 4/4 | 4/4 | 4/4 |
| `typed_map` | 4/4 | 4/4 | 4/4 |
| `anyOf_union` | 4/4 | 4/4 | 4/4 |
| `oneOf_union` | 4/4 | 4/4 | 4/4 |
| Root-level `allOf` | 4/4 | 0/4 (HTTP 400) | 0/4 (HTTP 400) |
| `ref_defs` | 4/4 | 4/4 | 4/4 |
| Root-level `$ref` (recursive) | 4/4 | 0/4 (HTTP 400) | 0/4 (HTTP 400) |
| Tuple (`prefixItems` + `items: false`) | 0/4 (HTTP 500) | 4/4 | 4/4 |
| `uniqueItems` | 0/4 | 0/4 | 0/4 |
| `if`/`then` | 3/4 | 4/4 | 0/4 |
| `cjk_keys` | 4/4 | 4/4 | 4/4 |
<!-- schema:end -->
