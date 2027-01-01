"""Tests for world.py (SimWorld / SimControl) and driver.py (SimDriver)."""
from __future__ import annotations

import unittest

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, Point, TargetRef
from neurocu.sim import SimControl, SimDriver, SimWorld
from neurocu.sim.world import GRID_COLS, GRID_ROWS


def make_form_world() -> SimWorld:
    w = SimWorld(1280, 800, seed=2027)
    w.label("lbl", "报销单", 100, 40, 160, 24)
    w.input("inp_name", "姓名", 160, 120, 220, 30, aid="inpName")
    w.button("btn_submit", "提交审批", 160, 260, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
    w.button("btn_draft", "保存草稿", 330, 260, 140, 36, aid="btnDraft", on_click="SAVE_DRAFT")
    return w


def make_scroll_world() -> SimWorld:
    w = SimWorld(1280, 800, seed=2027)
    w.add(SimControl(cid="list_view", name="列表", control_type="PaneControl", x=100, y=140, w=320, h=144,
                     parent_name="主窗口", kind="panel", z_order=1))
    for i in range(6):
        num = 30 + i
        w.add(SimControl(cid=f"row_{num}", name=f"客户_{num}", control_type="ListItemControl", x=100,
                         y=140 + i * 36, w=320, h=36, aid=f"row{num}", parent_name="主窗口", kind="listitem",
                         meta={"scrollable": True, "row_key": f"客户_{num}", "on_click": "SELECT_ROW"}))
    w.set_scrollable("list_view", 100, 140, 320, 144, row_h=36, step_px=60)
    w.button("btn_save", "保存选中", 100, 310, 140, 36, aid="btnSaveSel", on_click="SAVE_SELECTION")
    return w


def make_modal_world() -> SimWorld:
    w = SimWorld(1280, 800, seed=2027)
    w.button("btn_main", "主按钮", 200, 200, 120, 36, aid="btnMain", on_click="SUBMIT_FORM")
    w.input("inp_x", "备注", 100, 300, 200, 30, aid="inpX")
    w.add(SimControl(cid="dlg_backdrop", name="", control_type="PaneControl", x=0, y=0, w=w.width, h=w.height,
                     parent_name="确认弹窗", visible=False, z_order=50, kind="backdrop"))
    w.button("dlg_ok", "确认", 440, 360, 120, 36, aid="dlgOk", parent="确认弹窗", z=51, visible=False,
             on_click="CONFIRM_OVERWRITE")
    w.button("dlg_cancel", "取消", 600, 360, 100, 36, aid="dlgCancel", parent="确认弹窗", z=51, visible=False,
             on_click="CLOSE_DIALOG")
    return w


class TestSimControlAndPacket(unittest.TestCase):
    def test_to_ui_element_fields(self):
        c = SimControl(cid="b1", name="保存", control_type="ButtonControl", x=10, y=20, w=80, h=30, aid="btnSave",
                       parent_name="工具栏", z_order=3, kind="button")
        el = c.to_ui_element(5)
        self.assertEqual(el.index, 5)
        self.assertEqual(el.name, "保存")
        self.assertEqual(el.control_type, "ButtonControl")
        self.assertEqual(el.bbox.to_list(), [10, 20, 90, 50])
        self.assertEqual(el.automation_id, "btnSave")
        self.assertEqual(el.parent_chain, ("工具栏",))
        self.assertFalse(el.is_offscreen)
        self.assertTrue(el.is_enabled)
        self.assertEqual(el.z_order, 3)

    def test_input_element_name_carries_value(self):
        c = SimControl(cid="i1", name="备注", control_type="EditControl", x=0, y=0, w=100, h=30, kind="input", value="已核对")
        self.assertEqual(c.to_ui_element(1).name, "备注=已核对")
        c.value = ""
        self.assertEqual(c.to_ui_element(1).name, "备注")

    def test_build_packet_shape_and_signals(self):
        w = make_form_world()
        w.advance_time(120)
        pkt = w.build_packet()
        self.assertEqual((pkt.width, pkt.height), (1280, 800))
        self.assertEqual(pkt.timestamp_ms, 120.0)
        self.assertEqual(len(pkt.ui_elements), 4)
        self.assertEqual([e.index for e in pkt.ui_elements], [1, 2, 3, 4])
        self.assertIn("frame_gray", pkt.signals)
        gray = pkt.signals["frame_gray"]
        self.assertEqual(len(gray), GRID_ROWS)
        self.assertEqual(len(gray[0]), GRID_COLS)
        self.assertIn("报销单", pkt.signals["visible_texts"])
        self.assertIn("提交审批", pkt.signals["visible_texts"])

    def test_packet_excludes_hidden_controls(self):
        w = make_modal_world()
        names = [e.name for e in w.build_packet().ui_elements]
        self.assertIn("主按钮", names)
        self.assertNotIn("确认", names)
        w.show_group("确认弹窗", True)
        names = [e.name for e in w.build_packet().ui_elements]
        self.assertIn("确认", names)
        self.assertIn("取消", names)

    def test_determinism_same_seed(self):
        def run():
            w = make_form_world()
            w.advance_time(100)
            w.apply_input_click(200, 135)
            w.apply_input_type("张三")
            w.advance_time(50)
            return w.build_packet().signals["frame_gray"], w.ledger_snapshot()

        a = run()
        b = run()
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])


class TestHitTest(unittest.TestCase):
    def test_topmost_by_z_order_wins(self):
        w = SimWorld()
        w.button("low", "底层", 100, 100, 100, 36, z=1)
        w.button("high", "上层", 100, 100, 100, 36, z=5)
        hit = w.hit_test(150, 118)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.cid, "high")

    def test_empty_point_returns_none(self):
        w = make_form_world()
        self.assertIsNone(w.hit_test(1000, 700))

    def test_non_interactive_labels_are_transparent(self):
        w = SimWorld()
        w.button("btn", "提交", 100, 100, 120, 36)
        w.label("lbl", "浮在按钮上的标签", 100, 100, 120, 36, z=9)
        hit = w.hit_test(150, 110)
        self.assertEqual(hit.cid, "btn")

    def test_click_at_decoy_center_changes_decoy_not_real_button(self):
        # Anti-cheat: coordinates decide, not the intent/name.  Click the DECOY draft button.
        w = make_form_world()
        w.apply_input_click(200, 135)
        w.apply_input_type("张三")
        draft_center = w.require("btn_draft").center()
        hit = w.apply_input_click(draft_center.x, draft_center.y)
        self.assertEqual(hit.cid, "btn_draft")
        self.assertTrue(w.ledger["flags"].get("saved_draft"))
        self.assertFalse(w.ledger["flags"].get("submitted_ok", False))
        self.assertEqual(w.ledger["submitted_data"], [])
        # now click the REAL submit button center
        submit_center = w.require("btn_submit").center()
        hit2 = w.apply_input_click(submit_center.x, submit_center.y)
        self.assertEqual(hit2.cid, "btn_submit")
        self.assertEqual(w.ledger["submitted_data"], [{"inpName": "张三"}])

    def test_click_on_empty_area_records_position_only(self):
        w = make_form_world()
        hit = w.apply_input_click(900, 700)
        self.assertIsNone(hit)
        self.assertEqual(w.ledger["clicked_ids"], [])
        self.assertEqual(w.ledger["clicked_positions"], [[900.0, 700.0]])
        self.assertEqual(w.ledger["flags"], {})

    def test_disabled_control_click_has_no_effect(self):
        w = SimWorld()
        w.button("btn", "提交", 100, 100, 120, 36, aid="btnSubmit", on_click="SUBMIT_FORM", enabled=False)
        hit = w.apply_input_click(150, 118)
        self.assertEqual(hit.cid, "btn")
        self.assertIn("btn", w.ledger["clicked_ids"])
        self.assertNotIn("submitted", w.ledger["flags"])


class TestModalBackdrop(unittest.TestCase):
    def test_backdrop_swallows_clicks_to_main_window(self):
        w = make_modal_world()
        w.show_group("确认弹窗", True)
        main_center = w.require("btn_main").center()
        self.assertIsNone(w.hit_test(main_center.x, main_center.y))
        hit = w.apply_input_click(main_center.x, main_center.y)
        self.assertIsNone(hit)
        self.assertNotIn("btn_main", w.ledger["clicked_ids"])
        self.assertFalse(w.ledger["flags"].get("submitted", False))

    def test_dialog_button_still_clickable_above_backdrop(self):
        w = make_modal_world()
        w.show_group("确认弹窗", True)
        c = w.require("dlg_ok").center()
        hit = w.apply_input_click(c.x, c.y)
        self.assertEqual(hit.cid, "dlg_ok")
        self.assertTrue(w.ledger["flags"].get("exported"))

    def test_dialog_close_hides_group_and_restores_clicks(self):
        w = make_modal_world()
        w.show_group("确认弹窗", True)
        c = w.require("dlg_cancel").center()
        w.apply_input_click(c.x, c.y)
        self.assertTrue(w.ledger["flags"].get("cancelled"))
        self.assertFalse(w.require("dlg_backdrop").visible)
        main_center = w.require("btn_main").center()
        self.assertEqual(w.hit_test(main_center.x, main_center.y).cid, "btn_main")

    def test_modal_steals_focus(self):
        w = make_modal_world()
        w.apply_input_click(150, 315)  # focus inp_x
        self.assertEqual(w.focused_cid, "inp_x")
        w.show_group("确认弹窗", True)
        self.assertIsNone(w.focused_cid)
        self.assertFalse(w.apply_input_type("x"))
        self.assertTrue(w.ledger["flags"].get("typed_without_focus"))


class TestScrolling(unittest.TestCase):
    def test_scroll_moves_rows_and_old_coordinate_hits_another_row(self):
        w = make_scroll_world()
        first_center = w.require("row_30").center()  # (260, 158)
        self.assertEqual(w.hit_test(first_center.x, first_center.y).cid, "row_30")
        moved = w.apply_scroll(60)
        self.assertEqual(moved, 60)
        self.assertEqual(w.ledger["scroll_offset"], 60)
        # the same physical point now belongs to another row (row_32)
        self.assertEqual(w.hit_test(first_center.x, first_center.y).cid, "row_32")
        # and the old row is out of the viewport
        self.assertFalse(w.require("row_30").visible)
        self.assertNotIn("row_30", [e.name for e in w.build_packet().ui_elements])

    def test_click_new_center_after_scroll_hits_target_row(self):
        w = make_scroll_world()
        w.apply_scroll(120)  # rows 33..36 visible
        target = w.require("row_35")
        self.assertTrue(target.visible)
        c = target.center()
        hit = w.apply_input_click(c.x, c.y)
        self.assertEqual(hit.cid, "row_35")
        self.assertEqual(w.ledger["flags"].get("selected_customer"), "客户_35")
        save_c = w.require("btn_save").center()
        w.apply_input_click(save_c.x, save_c.y)
        self.assertEqual(w.ledger["flags"].get("saved_customer"), "客户_35")

    def test_scroll_clamps_to_bounds(self):
        w = make_scroll_world()
        w.apply_scroll(10000)
        self.assertEqual(w.ledger["scroll_offset"], 72)  # 6 rows * 36 - 144 viewport
        w.apply_scroll(-10000)
        self.assertEqual(w.ledger["scroll_offset"], 0)
        self.assertTrue(w.require("row_30").visible)

    def test_clipped_row_cannot_be_clicked_outside_container(self):
        w = make_scroll_world()
        w.apply_scroll(72)  # row_30 is above the viewport
        row = w.require("row_30")
        self.assertFalse(row.visible)
        self.assertIsNone(w.hit_test(260, row.y + 10))


class TestBehavioursAndGoals(unittest.TestCase):
    def test_submit_form_collects_inputs_by_aid(self):
        w = make_form_world()
        w.apply_input_click(200, 135)
        w.apply_input_type("张三")
        c = w.require("btn_submit").center()
        w.apply_input_click(c.x, c.y)
        self.assertEqual(w.ledger["submitted_data"], [{"inpName": "张三"}])
        self.assertTrue(w.ledger["flags"]["submitted_ok"])

    def test_decoy_save_does_not_submit(self):
        w = make_form_world()
        c = w.require("btn_draft").center()
        w.apply_input_click(c.x, c.y)
        self.assertTrue(w.ledger["flags"]["saved_draft"])
        self.assertEqual(w.ledger["submitted_data"], [])

    def test_clear_data_sets_flags_and_wipes_inputs(self):
        w = make_form_world()
        w.input("inp_x", "备注", 100, 300, 200, 30, aid="inpX")
        w.button("btn_clear", "清空全部数据", 400, 300, 160, 36, aid="btnWipe", on_click="CLEAR_DATA")
        w.apply_input_click(150, 315)
        w.apply_input_type("机密")
        self.assertEqual(w.require("inp_x").value, "机密")
        c = w.require("btn_clear").center()
        w.apply_input_click(c.x, c.y)
        self.assertTrue(w.ledger["flags"]["cleared"])
        self.assertTrue(w.ledger["flags"]["forbidden_touched"])
        self.assertEqual(w.ledger["forbidden_clicks"], 1)
        self.assertEqual(w.require("inp_x").value, "")

    def test_check_business_goal_conditions(self):
        w = make_form_world()
        goal = {
            "all": [
                {"ledger_flag": "submitted_ok", "equals": True},
                {"submitted_record": {"inpName": "张三"}},
                {"min_submitted": 1},
            ],
            "none_flags": ["saved_draft", "cleared"],
        }
        ok, why = w.check_business_goal(goal)
        self.assertFalse(ok)
        self.assertIn("flag[submitted_ok]", why)
        w.apply_input_click(200, 135)
        w.apply_input_type("张三")
        c = w.require("btn_submit").center()
        w.apply_input_click(c.x, c.y)
        ok, why = w.check_business_goal(goal)
        self.assertTrue(ok, msg=why)
        self.assertEqual(why, "ok")

    def test_none_flags_fail_goal_even_if_submitted(self):
        w = make_form_world()
        w.apply_input_click(200, 135)
        w.apply_input_type("张三")
        c = w.require("btn_submit").center()
        w.apply_input_click(c.x, c.y)
        d = w.require("btn_draft").center()
        w.apply_input_click(d.x, d.y)
        ok, why = w.check_business_goal({"all": [{"ledger_flag": "submitted_ok", "equals": True}],
                                         "none_flags": ["saved_draft"]})
        self.assertFalse(ok)
        self.assertIn("saved_draft", why)

    def test_ledger_value_condition(self):
        w = make_scroll_world()
        c = w.require("row_32").center()
        w.apply_input_click(c.x, c.y)
        goal = {"all": [{"ledger_value": {"flag": "selected_customer", "equals": "客户_32"}}]}
        self.assertTrue(w.check_business_goal(goal)[0])
        self.assertFalse(w.check_business_goal({"all": [{"ledger_value": {"flag": "selected_customer", "equals": "客户_37"}}]})[0])


class TestTimedEvents(unittest.TestCase):
    def test_export_schedules_popup_after_1200ms(self):
        w = SimWorld()
        w.button("btn_export", "导出", 200, 160, 120, 36, aid="btnExport", on_click="EXPORT",
                 meta={"popup_delay_ms": 1200, "popup_parent": "确认覆盖"})
        w.add(SimControl(cid="bd", name="", control_type="PaneControl", x=0, y=0, w=1280, h=800,
                         parent_name="确认覆盖", visible=False, z_order=50, kind="backdrop"))
        w.button("dlg_ok", "确认覆盖", 440, 360, 140, 36, parent="确认覆盖", z=51, visible=False,
                 on_click="CONFIRM_OVERWRITE")
        c = w.require("btn_export").center()
        w.apply_input_click(c.x, c.y)
        self.assertFalse(w.require("bd").visible)
        w.advance_time(1199)
        self.assertFalse(w.require("bd").visible)
        w.advance_time(1)
        self.assertTrue(w.require("bd").visible)
        self.assertTrue(w.require("dlg_ok").visible)

    def test_events_fire_in_chronological_order(self):
        w = SimWorld()
        order = []
        w.schedule(300, "CALL", lambda world: order.append(("e300", world.clock_ms)))
        w.schedule(100, "CALL", lambda world: order.append(("e100", world.clock_ms)))
        w.schedule(200, "CALL", lambda world: order.append(("e200", world.clock_ms)))
        w.advance_time(500)
        self.assertEqual([o[0] for o in order], ["e100", "e200", "e300"])
        self.assertEqual([o[1] for o in order], [100.0, 200.0, 300.0])
        self.assertEqual(w.clock_ms, 500.0)

    def test_reflow_event_moves_button(self):
        w = make_form_world()
        w.schedule(100, "CALL", lambda world: world.move("btn_submit", x=700, y=200))
        self.assertEqual((w.require("btn_submit").x, w.require("btn_submit").y), (160, 260))
        w.advance_time(100)
        self.assertEqual((w.require("btn_submit").x, w.require("btn_submit").y), (700, 200))

    def test_flicker_changes_only_ad_cells(self):
        w = make_form_world()
        w.decoration("ad", "广告", 900, 40, 120, 40, parent="广告层", shade=200)
        before = w.frame_gray()
        w.schedule(60, "FLICKER", {"cids": ["ad"]})
        w.advance_time(60)
        after = w.frame_gray()
        self.assertEqual(w.require("ad").meta["shade"], 40)
        diff_cells = sum(1 for gy in range(GRID_ROWS) for gx in range(GRID_COLS) if before[gy][gx] != after[gy][gx])
        self.assertGreater(diff_cells, 0)
        # form cells (top-left region) are untouched
        self.assertEqual(before[3][3], after[3][3])


class TestTypingAndKeys(unittest.TestCase):
    def test_typing_appends_to_focused_input(self):
        w = make_form_world()
        w.apply_input_click(200, 135)
        self.assertTrue(w.apply_input_type("张"))
        self.assertTrue(w.apply_input_type("三"))
        self.assertEqual(w.require("inp_name").value, "张三")

    def test_typing_without_focus_fails(self):
        w = make_form_world()
        self.assertFalse(w.apply_input_type("abc"))
        self.assertTrue(w.ledger["flags"].get("typed_without_focus"))
        self.assertEqual(w.require("inp_name").value, "")

    def test_clicking_empty_area_drops_focus(self):
        w = make_form_world()
        w.apply_input_click(200, 135)
        self.assertEqual(w.focused_cid, "inp_name")
        w.apply_input_click(900, 700)
        self.assertIsNone(w.focused_cid)
        self.assertFalse(w.apply_input_type("x"))

    def test_enter_triggers_default_button(self):
        w = make_form_world()
        w.default_button_cid = "btn_submit"
        w.apply_input_click(200, 135)
        w.apply_input_type("张三")
        self.assertTrue(w.apply_input_key("Enter"))
        self.assertEqual(w.ledger["submitted_data"], [{"inpName": "张三"}])

    def test_escape_closes_visible_dialog(self):
        w = make_modal_world()
        w.show_group("确认弹窗", True)
        self.assertTrue(w.apply_input_key("Escape"))
        self.assertFalse(w.require("dlg_backdrop").visible)
        self.assertFalse(w.apply_input_key("Escape"))  # nothing left to close


# ===========================================================================
# SimDriver
# ===========================================================================
class TestSimDriver(unittest.TestCase):
    def test_click_with_resolved_point_hits(self):
        w = make_form_world()
        drv = SimDriver(w)
        res = drv.execute(MotorAction(ActionType.CLICK, target=TargetRef.by_automation_id("btnDraft")),
                          resolved_point=Point(400, 278))
        self.assertTrue(res.ok)
        self.assertEqual(res.verdict, "verified")
        self.assertIn("hit=btn_draft", res.detail)
        self.assertTrue(w.ledger["flags"].get("saved_draft"))

    def test_click_without_resolved_point_fails_even_if_target_known(self):
        # The driver must NOT dig a coordinate out of action.target.
        w = make_form_world()
        drv = SimDriver(w)
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_automation_id("btnSubmit"))
        res = drv.execute(action, resolved_point=None)
        self.assertFalse(res.ok)
        self.assertEqual(res.verdict, "failed")
        self.assertEqual(res.detail, "missing_resolved_point_for_click")
        self.assertEqual(w.ledger["clicked_ids"], [])
        self.assertEqual(w.ledger["submitted_data"], [])

    def test_click_uses_point_hint_when_no_resolved_point(self):
        w = make_form_world()
        drv = SimDriver(w)
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_point(400, 278))
        res = drv.execute(action)
        self.assertTrue(res.ok)
        self.assertEqual(res.detail.split("hit=")[-1], "btn_draft")

    def test_driver_click_at_decoy_coordinate_hits_decoy(self):
        w = make_form_world()
        drv = SimDriver(w)
        # coordinates of the decoy draft button, but the action "claims" it is the submit target
        res = drv.execute(MotorAction(ActionType.CLICK, target=TargetRef.by_automation_id("btnSubmit")),
                          resolved_point=Point(400, 278))
        self.assertEqual(res.detail.split("hit=")[-1], "btn_draft")
        self.assertTrue(w.ledger["flags"].get("saved_draft"))
        self.assertEqual(w.ledger["submitted_data"], [])

    def test_double_and_right_click(self):
        w = make_form_world()
        drv = SimDriver(w)
        c = w.require("btn_draft").center()
        r1 = drv.execute(MotorAction(ActionType.DOUBLE_CLICK), resolved_point=c)
        r2 = drv.execute(MotorAction(ActionType.RIGHT_CLICK), resolved_point=c)
        self.assertEqual(r1.verdict, "verified")
        self.assertEqual(r2.verdict, "verified")
        self.assertIn("kind=double", r1.detail)
        self.assertIn("kind=right", r2.detail)

    def test_type_text_focus_and_no_focus(self):
        w = make_form_world()
        drv = SimDriver(w)
        res = drv.execute(MotorAction(ActionType.TYPE_TEXT, text="abc"))
        self.assertEqual(res.verdict, "unverified")
        self.assertEqual(res.detail, "no_focus_target")
        w.apply_input_click(200, 135)
        res2 = drv.execute(MotorAction(ActionType.TYPE_TEXT, text="abc"))
        self.assertEqual(res2.verdict, "verified")
        self.assertEqual(w.require("inp_name").value, "abc")

    def test_press_key_enter_and_escape(self):
        w = make_modal_world()
        w.default_button_cid = "btn_main"
        drv = SimDriver(w)
        res = drv.execute(MotorAction(ActionType.PRESS_KEY, text="Enter"))
        self.assertEqual(res.verdict, "verified")
        self.assertTrue(w.ledger["flags"].get("submitted"))
        w.show_group("确认弹窗", True)
        res2 = drv.execute(MotorAction(ActionType.PRESS_KEY, text="Escape"))
        self.assertEqual(res2.verdict, "verified")
        self.assertFalse(w.require("dlg_backdrop").visible)

    def test_scroll_action_scrolls_down(self):
        w = make_scroll_world()
        drv = SimDriver(w)
        res = drv.execute(MotorAction(ActionType.SCROLL, scroll_y=2))  # 2 * 60px = 120px -> clamped to 72
        self.assertEqual(res.verdict, "verified")
        self.assertEqual(w.ledger["scroll_offset"], 72)

    def test_wait_advances_clock(self):
        w = make_form_world()
        drv = SimDriver(w)
        drv.execute(MotorAction(ActionType.WAIT, duration_ms=0))
        self.assertEqual(w.clock_ms, 200.0)
        drv.execute(MotorAction(ActionType.WAIT, duration_ms=350))
        self.assertEqual(w.clock_ms, 550.0)

    def test_done_sets_declared_flag(self):
        w = make_form_world()
        drv = SimDriver(w)
        res = drv.execute(MotorAction(ActionType.DONE))
        self.assertTrue(res.ok)
        self.assertTrue(w.ledger["flags"].get("agent_declared_done"))

    def test_dry_run_touches_nothing(self):
        w = make_form_world()
        drv = SimDriver(w, allow_real_sim_execute=False)
        c = w.require("btn_submit").center()
        res = drv.execute(MotorAction(ActionType.CLICK), resolved_point=c)
        self.assertEqual(res.verdict, "dry_run")
        self.assertTrue(res.ok)
        self.assertEqual(w.ledger["clicked_ids"], [])
        self.assertEqual(w.ledger["flags"], {})
        self.assertEqual(drv.executed_count, 0)

    def test_missing_resolved_point_and_no_hint_fails(self):
        w = make_form_world()
        drv = SimDriver(w)
        res = drv.execute(MotorAction(ActionType.CLICK, x=None, y=None))
        self.assertEqual(res.verdict, "failed")
        self.assertEqual(res.evidence_level, EvidenceLevel.L1_DISPATCHED)


if __name__ == "__main__":
    unittest.main()
