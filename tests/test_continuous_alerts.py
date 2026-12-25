import unittest
from tools.continuous_alerts import rate

class AlertTest(unittest.TestCase):
    def test_alarm_rate_deduplicates_per_window(self):
        windows=[{'window_id':'n','site_id':'A','split':'test','start_s':'0','end_s':'3600','label':'0'},
                 {'window_id':'p','site_id':'A','split':'test','start_s':'3600','end_s':'3700','label':'1'}]
        alarms=[{'alarm_id':'f1','window_id':'n','time_s':'100'},
                {'alarm_id':'f2','window_id':'n','time_s':'102'},
                {'alarm_id':'f3','window_id':'n','time_s':'300'},
                {'alarm_id':'p1','window_id':'p','time_s':'3630'}]
        res=rate(windows,alarms,5)['splits']['test']
        self.assertEqual(res['deduplicated_false_alarms'],2)
        self.assertEqual(res['false_alarms_per_negative_hour'],2)
        self.assertEqual(res['positive_window_sensitivity'],1)

    def test_overlapping_windows_rejected(self):
        windows=[{'window_id':str(i),'site_id':'A','split':'test',
                 'start_s':str(i*10),'end_s':'100','label':'0'} for i in range(2)]
        with self.assertRaisesRegex(ValueError,'overlapping'):
            rate(windows,[])

    def test_alarm_outside_window_rejected(self):
        w=[{'window_id':'A','site_id':'S','split':'test','start_s':'5','end_s':'10','label':'0'}]
        with self.assertRaisesRegex(ValueError,'outside'):
            rate(w,[{'alarm_id':'one','window_id':'A','time_s':'10'}])

if __name__=='__main__':unittest.main()
