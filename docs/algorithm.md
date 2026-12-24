Признак	Тип	Группа
monthly_fee	float	numeric (непрерывная сумма)
usage_hours	float	numeric (непрерывная)
support_requests	int	numeric (счётчик)
account_age_months	int	numeric (счётчик)
failed_payments	int	numeric (счётчик)
autopay_enabled	int (0/1)	numeric — бинарный флаг
region	str	categorical
device_type	str	categorical
payment_method	str	categorical
churn — целевая, в X не входит.