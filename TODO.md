# Django YOLO Detection - Lane-Aware Alerts TODO

## Current Progress
**Previous migration complete** ✅ Pure Django YOLO app ready.

## New Task: Fix Cross-Lane Alerts (Approved Plan)
**Goal**: Distance alerts + red bounding boxes only for same-lane vehicles (center ±35%). Grey label/box for far-lane. User confirmed lane-position filtering.

**Breakdown**:
- [x] Step 1: Update detection/views.py - Add SAME_LANE_RATIO, filter colors/boxes by center_x position, red boxes for danger/caution, update legend & stats ✅
- [ ] Step 2: Test - python manage.py runserver + multi-lane video → verify far-lane grey, same-lane colored/red-boxed
- [ ] Step 3: Complete - attempt_completion

**Post-edit**: Runserver and test video upload at http://127.0.0.1:8000/
