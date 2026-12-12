Read each pair as a NYC apartment-history auditor. Decide if the two ads describe the same physical apartment. You do not know the model's grouping or rents. Review the entire older and later ads, including the unit identifiers and layout details. A floor may be inferred from a label. Photo and floor-plan counts are counts of source keys. A shared key means the same media, which brokers can reuse. A property identifier can also be recycled. A missing field carries no evidence.

Choose one verdict and a concrete reason of 5–18 words. Use the most informative evidence. Do not infer a different apartment from a bedroom, bath or area change alone. A conversion, office, alcove, explicit renovation, typo or generic building template may explain it. Give more weight to the ad's own explicit unit, line, floor, exposures, configuration and distinctive features than to coded counts. If the evidence is insufficient, say so. No lookup or inferred facts.

- same means affirmative evidence of the same physical home, including a plausible conversion corroborated by other details.
- different means clear evidence of different homes, such as distinct floor and unit claims confirmed by both ads, or multiple independent incompatible specifics.
- unclear means no clear resolution, such as sparse boilerplate, generic alternatives, or only a count discrepancy.

For each row choose a single primary reason code from unit, floor, layout, conversion, outdoor, media, copy, sparse, other. Format the CSV in input order with header pair,verdict,code,reason. Do not include any rents. Every pair must appear once. Quote fields containing commas.

Both descriptions are stored in older.text and later.text. Each side's full and half are the bathroom counts, area is square feet, plans is the number of plan keys. Read those exact fields. For sparse pairs, a shared label and property ID alone are insufficient. For reused photos, separate generic building marketing from details specific to this unit. Use unclear if the only pro or con is one uncorroborated difference. Give more weight to independent detail in the descriptions than to a floor mechanically implied by a unit label.
