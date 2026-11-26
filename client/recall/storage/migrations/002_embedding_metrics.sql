-- Model-input metrics recorded at embedding time (original image size stays on
-- the snapshot row; these describe the payload actually sent to the server).
ALTER TABLE snapshots ADD COLUMN embedding_width INTEGER;
ALTER TABLE snapshots ADD COLUMN embedding_height INTEGER;
ALTER TABLE snapshots ADD COLUMN embedding_payload_bytes INTEGER;
