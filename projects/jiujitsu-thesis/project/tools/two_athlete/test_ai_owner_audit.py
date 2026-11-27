import unittest
from ai_owner_audit import validate_history
from ai_owner_train import order


class HistoryTests(unittest.TestCase):
    def fixture(self):
        plans=[dict(image_id=str(i),flip=bool(i%2)) for i in range(16)]
        rows=[dict(step=s+1,input_index=i,image_id=plans[i]['image_id'],flip=plans[i]['flip'],loss=.1,gradient_norm=.1) for s,i in enumerate(order()[:20])]
        return rows,plans

    def test_complete_order_valid(self):
        rows,plans=self.fixture();validate_history(rows,plans,20)

    def test_external_id_rejected(self):
        rows,plans=self.fixture();rows[0]['image_id']='external'
        with self.assertRaises(ValueError):validate_history(rows,plans,20)

    def test_wrong_flip_rejected(self):
        rows,plans=self.fixture();rows[0]['flip']=not rows[0]['flip']
        with self.assertRaises(ValueError):validate_history(rows,plans,20)

    def test_missing_step_rejected(self):
        rows,plans=self.fixture()
        with self.assertRaises(ValueError):validate_history(rows[:-1],plans,20)

    def test_nonfinite_receipt_rejected(self):
        rows,plans=self.fixture();rows[0]['loss']=float('nan')
        with self.assertRaises(ValueError):validate_history(rows,plans,20)


if __name__=='__main__':unittest.main()
