# ISO / AAIS / ACORD public catalog (P1)

The forge samples **form numbers** from a closed public ISO commercial-lines
list. Coverage *keys* stay the P0 ontology (`property`, `general_liability`,
`auto`, `inland_marine`, `crime`, `equipment_breakdown`, `umbrella`). This
file is the citation surface for those form ids — not a licensed ISO library
and not a claim that edition dates are in scope.

## Sources

Public names and numbering, not paywalled form text:

- ISO commercial-lines numbering (line prefix + 00/10/20/21 series), as
  summarized in public agent/underwriting references such as
  [QuoteSweep — ISO commercial lines forms](https://www.quotesweep.com/blog/iso-commercial-lines-forms)
  and IRMI definitions for the Building and Personal Property Coverage Form
  and commercial property coverage forms.
- ISO Commercial Property program overview (public training extracts):
  CP 00 10, CP 00 17, CP 10 10 / 10 20 / 10 30, IL 00 17 Common Policy
  Conditions ([example](https://www.rnc-pro.com/rnc-pro/pfm/100/130_0100.HTM)).
- ACORD applications (125 commercial, 126 GL, 140 property) for the
  mailing-address vs premises/risk-address field split. Addresses are
  copied binder → policy and are **not** a discrepancy class.

AAIS publishes a parallel advisory library. This catalog uses ISO numbering
because it is the public form-id language underwriters already cite on
schedules; AAIS ids are not mixed in.

## Forms in the generator pool (`FORMS`)

| Id | Public name |
|---|---|
| CP 00 10 | Building and Personal Property Coverage Form |
| CP 10 30 | Causes of Loss — Special Form |
| IL 00 17 | Common Policy Conditions |
| CG 00 01 | Commercial General Liability Coverage Form (occurrence) |
| CA 00 01 | Business Auto Coverage Form |
| CM 00 01 | Commercial Inland Marine Conditions |
| CR 00 21 | Commercial Crime Coverage Form (Discovery Form) |
| CU 00 01 | Commercial Liability Umbrella Coverage Form |
| EB 00 20 | Equipment Breakdown Protection Coverage Form |

`FORM_MISSING` drops an agreed form from the policy. `FORM_ADDED` attaches a
form that was not on the binder: easy difficulty uses **CG 21 47**
(Employment-Related Practices Exclusion); high difficulty uses a similar
form number (e.g. CP 00 10 → CP 00 17, CG 00 01 → CG 00 02 claims-made).

## Dropped / replaced placeholders

| Was | Why |
|---|---|
| CP 00 01 | Not a public ISO CP coverage form. The CP 00-series coverage forms in public catalogs start at CP 00 10 (BPP), CP 00 17 (condo association), CP 00 30 (business income), etc. |
| GL 04 02 | ISO GL uses the **CG** prefix, not GL. No public ISO form GL 04 02. |
| EB 00 01 | Not a public ISO equipment-breakdown id. Replaced with **EB 00 20** (Equipment Breakdown Protection Coverage Form). |
| GL 21 05 (FORM_ADDED payload) | Same nonstandard GL prefix. Replaced with **CG 21 47**. |

## Kept unchanged

Coverage keys, the 13 `DiscrepancyType` ids, and CONTRACTS.md weights.
