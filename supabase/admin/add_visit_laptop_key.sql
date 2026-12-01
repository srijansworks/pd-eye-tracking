-- =====================================================================
-- Device key for the VISIT LAPTOP (hosted Supabase, SQL Editor → Run).
--
-- `python -m pdml.visit <visit> --upload` sends eye, wrist AND gait batches
-- with one key. An 'eye' key is refused for wrist/gait data ("device
-- modality eye cannot upload wrist data"), so the laptop that collects
-- everything needs a key with modality 'other'.
--
-- COPY device_key FROM THE RESULT NOW: only its hash is stored.
-- Put it in eye-tracking/.env as EYETRACK_DEVICE_KEY (replacing the eye-only
-- key). Never commit or share it.
-- =====================================================================
with k as materialized (
  select 'dk_' || replace(gen_random_uuid()::text, '-', '') || replace(gen_random_uuid()::text, '-', '') as key
), d as (
  insert into public.devices (study_id, name, modality, key_hash, key_prefix)
  select s.id, 'Visit laptop (glasses + wrist bands + phone CSV)', 'other',
         sha256(convert_to(k.key, 'UTF8')), left(k.key, 10)
  from public.studies s, k
  where s.name = 'Conrad PD pilot'
  returning id, study_id
)
select (select key from k) as device_key, d.id as device_id, d.study_id from d;
