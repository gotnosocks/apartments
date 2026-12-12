# What does the ad say about a rent incentive?

Read the earlier and later descriptions independently. If the second
field is null the descriptions are identical. An empty string means
there was no text. Never assume a disappearance or withdrawal from
an omitted term alone. Judge the words of each version separately.

* `offer` states a free-rent offer or rent credit for this home.
  Include conditional and alternative offers if a definite incentive
  is named. Net rent alone with no concession details is unclear.
* `withdrawn` explicitly says a rent concession was removed,
  expired or is no longer offered. An expired-looking date is
  insufficient.
* `none` has no claim of a rent incentive for this ad. A free
  amenity, free parking, no broker fee, security deposit, gift or
  credit check is not free rent.
* `unclear` is ambiguous, including generic claims, contradictory
  offers or building-level copy without a clear offer for this home.

Use CSV header `id,earlier,later,quote`. Provide one exact contiguous
2–15 word quote for an offer or withdrawal, preferring the later
text if both qualify. Keep the quote blank if neither qualifies.
No contacts, names, dollar amounts or masked tokens in quotes.
Do not look at other files or infer anything from position or price.
