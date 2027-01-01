"""matcher 测试：限定词冲突防错配、一对一、低分拒绝、几何辅助、候选筛选。"""
import unittest

from neurocu.form_filler import (
    FieldRequest,
    FormFieldControl,
    build_mapping,
    has_qualifier_conflict,
    text_similarity,
)
from neurocu.form_filler.matcher import CONFLICT_CAP, normalize_text


def C(cid, role="edit", label="", **kw):
    return FormFieldControl(control_id=cid, role=role, label=label, **kw)


class TestTextSimilarity(unittest.TestCase):
    def test_exact_equal_scores_1(self):
        self.assertEqual(text_similarity("发票抬头", "发票抬头")[0], 1.0)

    def test_normalized_equal_scores_09(self):
        s, _ = text_similarity("发票抬头", "发票抬头（必填）")
        self.assertAlmostEqual(s, 0.9)
        s2, _ = text_similarity("发票抬头", " 发票 抬头 * ")
        self.assertAlmostEqual(s2, 0.9)

    def test_containment_small_gap_scores_075(self):
        s, _ = text_similarity("地址", "收货地址栏")
        self.assertAlmostEqual(s, 0.75)

    def test_containment_big_gap_falls_to_jaccard(self):
        s, _ = text_similarity("名称", "名称请填写完整工商注册全称信息")
        self.assertLess(s, 0.75)
        self.assertGreaterEqual(s, 0.30)
        self.assertLessEqual(s, 0.60)

    def test_jaccard_range(self):
        s, _ = text_similarity("开户银行", "银行账号")
        self.assertGreaterEqual(s, 0.30)
        self.assertLessEqual(s, 0.60)

    def test_disjoint_zero(self):
        self.assertEqual(text_similarity("电话", "邮箱")[0], 0.0)

    def test_empty_zero(self):
        self.assertEqual(text_similarity("", "地址")[0], 0.0)
        self.assertEqual(text_similarity("地址", "")[0], 0.0)


class TestQualifierConflict(unittest.TestCase):
    def test_invoice_vs_register_capped(self):
        s, note = text_similarity("发票邮寄地址", "注册地址")
        self.assertLess(s, 0.35)
        self.assertLessEqual(s, CONFLICT_CAP)
        self.assertIn("冲突", note)

    def test_company_vs_personal_capped(self):
        self.assertLess(text_similarity("公司地址", "个人地址")[0], 0.35)

    def test_shipping_vs_return_capped(self):
        self.assertLess(text_similarity("发货仓", "退货仓")[0], 0.35)

    def test_main_vs_sub_account_capped(self):
        self.assertLess(text_similarity("主账号", "子账号")[0], 0.35)

    def test_same_qualifier_not_conflict(self):
        self.assertFalse(has_qualifier_conflict("发票邮寄地址", "发票邮寄地址"))
        # 同限定词不惩罚：Jaccard(4/6)≈0.667 → 0.5，高于冲突上限 0.30
        s, note = text_similarity("发票邮寄地址", "发票地址")
        self.assertGreater(s, CONFLICT_CAP)
        self.assertNotIn("冲突", note)

    def test_one_sided_qualifier_not_conflict(self):
        self.assertFalse(has_qualifier_conflict("地址", "注册地址"))

    def test_company_address_never_maps_invoice_or_personal(self):
        controls = [
            C("addr_inv", label="发票邮寄地址"),
            C("addr_reg", label="注册地址"),
            C("addr_person", label="个人地址"),
        ]
        reqs = [FieldRequest(key="company_addr", label_hint="公司地址", value="X")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"], [])
        self.assertEqual(m["unmapped"][0]["key"], "company_addr")

    def test_invoice_address_picks_invoice_not_register(self):
        controls = [
            C("addr_reg", label="注册地址"),
            C("addr_inv", label="发票邮寄地址"),
            C("addr_recv", label="收货地址"),
        ]
        reqs = [FieldRequest(key="inv_addr", label_hint="发票邮寄地址", value="上海市X路1号", required=True)]
        m = build_mapping(reqs, controls)
        self.assertEqual(len(m["mapped"]), 1)
        self.assertEqual(m["mapped"][0]["control_id"], "addr_inv")

    def test_shipping_vs_return_warehouse(self):
        controls = [C("wh_r", label="退货仓"), C("wh_s", label="发货仓")]
        reqs = [FieldRequest(key="ship_wh", label_hint="发货仓", value="华东一仓")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"][0]["control_id"], "wh_s")
        self.assertNotIn("wh_r", [x["control_id"] for x in m["mapped"]])


class TestCandidateFiltering(unittest.TestCase):
    def test_button_label_readonly_excluded(self):
        controls = [
            C("btn", role="button", label="提交"),
            C("lab", role="text_label", label="发票抬头"),
            C("ro", role="readonly", label="税额"),
            C("ro2", role="edit", label="发票备注", is_readonly=True),
        ]
        reqs = [FieldRequest(key="title", label_hint="发票抬头", value="某公司")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"], [])
        self.assertEqual(m["unused_controls"], [])

    def test_invisible_disabled_excluded(self):
        controls = [
            C("a", label="开户银行", is_visible=False),
            C("b", label="开户银行", is_enabled=False),
        ]
        reqs = [FieldRequest(key="bank", label_hint="开户银行", value="某行")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"], [])

    def test_all_fillable_roles_accepted(self):
        roles = ["edit", "combo", "check", "radio", "date", "picker", "spin"]
        controls = [C(f"c_{r}", role=r, label=f"字段{r}") for r in roles]
        reqs = [FieldRequest(key=f"k_{r}", label_hint=f"字段{r}", value="v") for r in roles]
        m = build_mapping(reqs, controls)
        self.assertEqual(len(m["mapped"]), 7)


class TestOneToOne(unittest.TestCase):
    def test_no_double_occupancy(self):
        controls = [C("only", label="联系电话")]
        reqs = [
            FieldRequest(key="phone", label_hint="联系电话", value="1"),
            FieldRequest(key="mobile", label_hint="联系电话", value="2"),
        ]
        m = build_mapping(reqs, controls)
        self.assertEqual(len(m["mapped"]), 1)
        self.assertEqual(len(m["unmapped"]), 1)
        self.assertIn("占用", m["unmapped"][0]["reason"])

    def test_assignment_prefers_global_optimum(self):
        # phone→c1 精确 1.0、→c2 规范化 0.9；mobile 两边均包含 0.75。
        # 全局最优唯一：phone→c1 + mobile→c2 = 1.75 > 1.65。
        controls = [C("c1", label="联系电话"), C("c2", label="联系电话（备用）")]
        reqs = [
            FieldRequest(key="mobile", label_hint="备用联系电话", value="2"),
            FieldRequest(key="phone", label_hint="联系电话", value="1"),
        ]
        m = build_mapping(reqs, controls)
        self.assertEqual(len(m["mapped"]), 2)
        got = {x["key"]: x["control_id"] for x in m["mapped"]}
        self.assertEqual(got["phone"], "c1")
        self.assertEqual(got["mobile"], "c2")

    def test_low_score_unmapped_with_reason(self):
        controls = [C("x", label="完全不相关字段")]
        reqs = [FieldRequest(key="k", label_hint="发票号码", value="1")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"], [])
        self.assertIn("需人工确认", m["unmapped"][0]["reason"])
        self.assertIn("x", m["unused_controls"])

    def test_duplicate_keys_rejected(self):
        with self.assertRaises(ValueError):
            build_mapping(
                [FieldRequest("k", "a", 1), FieldRequest("k", "b", 2)],
                [C("c", label="a")],
            )

    def test_duplicate_control_ids_rejected(self):
        with self.assertRaises(ValueError):
            build_mapping([FieldRequest("k", "a", 1)], [C("c", label="a"), C("c", label="b")])

    def test_multi_hint_takes_best(self):
        controls = [C("c", label="抬头")]
        reqs = [FieldRequest(key="t", label_hint=["公司名称", "抬头"], value="v")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"][0]["control_id"], "c")
        self.assertEqual(m["mapped"][0]["score"], 1.0)

    def test_unused_controls_reported(self):
        controls = [C("used", label="电话"), C("free", label="传真")]
        reqs = [FieldRequest(key="p", label_hint="电话", value="1")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["unused_controls"], ["free"])


class TestGeometryAssist(unittest.TestCase):
    def _two_same_label(self, bbox_a, bbox_b):
        return [
            C("lab", role="text_label", label="金额", bbox=[100, 100, 60, 20]),
            C("a", label="金额", bbox=bbox_a),
            C("b", label="金额", bbox=bbox_b),
        ]

    def test_geometry_breaks_tie_when_labels_identical(self):
        # a 在标签右侧 30px（合理），b 距离 1000px（不合理）
        controls = self._two_same_label([190, 100, 120, 20], [1200, 900, 120, 20])
        reqs = [FieldRequest(key="amt", label_hint="金额", value="1")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"][0]["control_id"], "a")
        self.assertGreater(m["mapped"][0]["score"], 1.0)  # 语义 1.0 + 几何辅助

    def test_geometry_never_rescues_low_semantic(self):
        # 语义极低但几何完美：绝不能靠距离入选
        controls = [
            C("lab", role="text_label", label="备注", bbox=[100, 100, 60, 20]),
            C("near", label="备注", bbox=[190, 100, 120, 20]),
        ]
        reqs = [FieldRequest(key="amt", label_hint="金额", value="100")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"], [])

    def test_below_label_geometry(self):
        controls = [
            C("lab", role="text_label", label="金额", bbox=[100, 100, 120, 20]),
            C("under", label="金额", bbox=[100, 130, 120, 20]),
            C("far", label="金额", bbox=[100, 600, 120, 20]),
        ]
        reqs = [FieldRequest(key="amt", label_hint="金额", value="1")]
        m = build_mapping(reqs, controls)
        self.assertEqual(m["mapped"][0]["control_id"], "under")

    def test_normalize_strips_parens_and_stars(self):
        self.assertEqual(normalize_text("发票抬头（必填）*"), "发票抬头")


if __name__ == "__main__":
    unittest.main()