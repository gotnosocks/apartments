# What amount does this apartment ad actually quote?

Read the entire description. Values marked [A] or [B] replace
numbers, in random order. They can be either prices or unrelated
numbers. [other] is an unrelated amount. One, both or neither token
may appear. Never infer which figure came first or use outside data.

For each of A and B give exactly one code.

* `absent` if that token is missing from the description.
* `gross` for a stated gross, face, actual monthly or monthly amount
  due before a concession is applied to this lease.
* `net` for a stated net, amortized or discounted monthly equivalent
  of this offer. Do not supply this interpretation from arithmetic.
* `ask` for a monthly rent for this apartment without a clear net or
  gross basis. Include an alternative lease duration for this unit.
* `other` for a different apartment, a fee, area, example, deposit,
  lump-sum discount, or anything clearly unrelated to this unit's rent.
* `unclear` for ambiguous or conflicting claims.

Use CSV header `id,A,B,quote_a,quote_b` in the exact input order.
For each token present, include a literal case-sensitive contiguous
substring of 1–16 words containing that token. Prefer wording that
establishes the amount's role. No contact details, personal names
or addresses. Leave the quote empty for absent. Do not read other
files or other verdicts.
