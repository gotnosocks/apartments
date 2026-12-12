create temp table history as
with ads as (select r.building,r.listing_id,r.split_unit,r.unit_id,split_part(r.page,'/',-1) as label,r.price_at,r.listed_floor,r.bedrooms,r.full_baths,r.half_baths,r.square_feet,r.label_unit from '/data1/apartments/pipeline/datasets/rows-909cb2223723d2e6.parquet' r),
focus as (select distinct a.building,a.split_unit from ads a semi join (select listing_id from 'output/identity/archive-candidates.parquet' where stratum='separate') using(listing_id))
select a.*,e.display_unit,e.property_id,e.photos,e.plans,e.txt from ads a semi join focus f using(building,split_unit) join 'output/identity/archive.parquet' e using(listing_id)
