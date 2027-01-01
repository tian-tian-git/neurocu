"""formatter 测试：enum/date/currency/int_range/text_maxlen 硬校验，绝不静默失真。"""
import datetime
import unittest

from neurocu.form_filler import FieldRequest, FormFieldControl, format_value


def C(role="edit", options=None, max_length=None):
    return FormFieldControl(
        control_id="c", role=role, label="L", options=options, max_length=max_length
    )


class TestEnum(unittest.TestCase):
    def test_exact_allowed(self):
        r = format_value("专票", {"type": "enum", "allowed": ["普票", "专票"]}, C("combo", ["普票", "专票"]))
        self.assertTrue(r["ok"])
        self.assertEqual(r["formatted"], "专票")

    def test_alias_mapping(self):
        rule = {"type": "enum", "allowed": ["增值税专用发票", "普通发票"],
                "mapping": {"专": "增值税专用发票"}}
        r = format_value("专", rule, C("combo", ["增值税专用发票", "普通发票"]))
        self.assertTrue(r["ok"])
        self.assertEqual(r["formatted"], "增值税专用发票")

    def test_unknown_rejected_no_first_item(self):
        r = format_value("电子票", {"type": "enum", "allowed": ["普票", "专票"]}, C("combo", ["普票", "专票"]))
        self.assertFalse(r["ok"])
        self.assertIsNone(r["formatted"])
        self.assertIn("绝不默认选第一项", r["error"])

    def test_alias_not_in_control_options_rejected(self):
        rule = {"type": "enum", "allowed": ["电子发票"], "mapping": {"电": "电子发票"}}
        r = format_value("电", rule, C("combo", ["普票", "专票"]))
        self.assertFalse(r["ok"])
        self.assertIn("实际可选项", r["error"])

    def test_no_pool_rejected(self):
        r = format_value("x", {"type": "enum"}, C("combo"))
        self.assertFalse(r["ok"])

    def test_control_options_as_pool(self):
        r = format_value("普票", {"type": "enum"}, C("combo", ["普票", "专票"]))
        self.assertTrue(r["ok"])


class TestDate(unittest.TestCase):
    def test_iso_passthrough(self):
        r = format_value("2027-01-01", {"type": "date", "pattern": "YYYY-MM-DD"}, C("date"))
        self.assertTrue(r["ok"])
        self.assertEqual(r["formatted"], "2027-01-01")

    def test_slash_normalized(self):
        r = format_value("2027/1/1", {"type": "date"}, C("date"))
        self.assertEqual(r["formatted"], "2027-01-01")

    def test_chinese_normalized(self):
        r = format_value("2027年1月1日", {"type": "date"}, C("date"))
        self.assertEqual(r["formatted"], "2027-01-01")

    def test_date_object(self):
        r = format_value(datetime.date(2027, 1, 1), {"type": "date"}, C("date"))
        self.assertEqual(r["formatted"], "2027-01-01")

    def test_feb_30_rejected(self):
        r = format_value("2027-02-30", {"type": "date"}, C("date"))
        self.assertFalse(r["ok"])
        self.assertIn("非法日期", r["error"])

    def test_feb_29_non_leap_rejected(self):
        self.assertFalse(format_value("2027年2月29日", {"type": "date"}, C("date"))["ok"])

    def test_leap_day_ok(self):
        r = format_value("2028-02-29", {"type": "date"}, C("date"))
        self.assertTrue(r["ok"])

    def test_custom_pattern(self):
        r = format_value("2027-01-01", {"type": "date", "pattern": "YYYY/MM/DD"}, C("date"))
        self.assertEqual(r["formatted"], "2027/01/01")

    def test_unknown_pattern_rejected(self):
        r = format_value("2027-01-01", {"type": "date", "pattern": "QQQQ-XX"}, C("date"))
        self.assertFalse(r["ok"])

    def test_garbage_rejected(self):
        self.assertFalse(format_value("明天下午", {"type": "date"}, C("date"))["ok"])


class TestCurrency(unittest.TestCase):
    def test_round_half_up(self):
        r = format_value(1234.565, {"type": "currency", "decimals": 2}, C())
        self.assertTrue(r["ok"])
        self.assertEqual(r["formatted"], "1234.57")

    def test_default_two_decimals(self):
        self.assertEqual(format_value(88, {"type": "currency"}, C())["formatted"], "88.00")

    def test_negative_rejected(self):
        r = format_value(-5, {"type": "currency"}, C())
        self.assertFalse(r["ok"])
        self.assertIn("负数金额", r["error"])

    def test_allow_negative(self):
        r = format_value(-5, {"type": "currency", "allow_negative": True}, C())
        self.assertTrue(r["ok"])
        self.assertEqual(r["formatted"], "-5.00")

    def test_thousands(self):
        r = format_value(1234567.891, {"type": "currency", "thousands": True}, C())
        self.assertEqual(r["formatted"], "1,234,567.89")

    def test_string_with_symbol_and_commas(self):
        r = format_value("￥1,234.5", {"type": "currency"}, C())
        self.assertEqual(r["formatted"], "1234.50")

    def test_bool_rejected(self):
        self.assertFalse(format_value(True, {"type": "currency"}, C())["ok"])

    def test_garbage_rejected(self):
        self.assertFalse(format_value("一百元", {"type": "currency"}, C())["ok"])

    def test_zero_decimals(self):
        r = format_value(99.6, {"type": "currency", "decimals": 0}, C())
        self.assertEqual(r["formatted"], "100")


class TestIntRangeAndMaxlen(unittest.TestCase):
    def test_in_range(self):
        r = format_value(50, {"type": "int_range", "min": 1, "max": 9999}, C("spin"))
        self.assertTrue(r["ok"])
        self.assertEqual(r["formatted"], "50")

    def test_above_max_rejected(self):
        r = format_value(10000, {"type": "int_range", "min": 1, "max": 9999}, C("spin"))
        self.assertFalse(r["ok"])
        self.assertIn("上限", r["error"])

    def test_below_min_rejected(self):
        self.assertFalse(format_value(0, {"type": "int_range", "min": 1}, C("spin"))["ok"])

    def test_non_integer_rejected(self):
        self.assertFalse(format_value(1.5, {"type": "int_range"}, C("spin"))["ok"])
        self.assertFalse(format_value(True, {"type": "int_range"}, C("spin"))["ok"])

    def test_maxlen_over_rejected_no_truncation(self):
        r = format_value("abcdefgh", {"type": "text_maxlen", "max": 5}, C())
        self.assertFalse(r["ok"])
        self.assertIsNone(r["formatted"])
        self.assertIn("不静默截断", r["error"])

    def test_control_max_length_enforced_without_rule(self):
        r = format_value("123456", None, C(max_length=5))
        self.assertFalse(r["ok"])

    def test_maxlen_boundary_ok(self):
        r = format_value("abcde", {"type": "text_maxlen", "max": 5}, C())
        self.assertTrue(r["ok"])


class TestRoleDefaults(unittest.TestCase):
    def test_check_bool_coercion(self):
        self.assertIs(format_value("是", None, C("check"))["formatted"], True)
        self.assertIs(format_value(False, None, C("check"))["formatted"], False)

    def test_check_non_bool_rejected(self):
        self.assertFalse(format_value("随便", None, C("check"))["ok"])

    def test_combo_default_uses_options(self):
        r = format_value("普票", None, C("combo", ["普票", "专票"]))
        self.assertTrue(r["ok"])
        self.assertFalse(format_value("不存在", None, C("combo", ["普票", "专票"]))["ok"])

    def test_spin_requires_number(self):
        self.assertTrue(format_value("42", None, C("spin"))["ok"])
        self.assertFalse(format_value("四十二", None, C("spin"))["ok"])

    def test_none_rejected(self):
        self.assertFalse(format_value(None, None, C())["ok"])

    def test_unknown_rule_type_rejected(self):
        r = format_value("x", {"type": "mystery"}, C())
        self.assertFalse(r["ok"])
        self.assertIn("未知格式规则", r["error"])


if __name__ == "__main__":
    unittest.main()