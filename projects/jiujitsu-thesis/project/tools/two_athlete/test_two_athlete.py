import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from two_athlete_track import mask_bbox, read_slot_logits, validate_prompts


class TrackingContractTest(unittest.TestCase):
    def prompt(self):
        return {"source_frame_index":0,"frame_size":[100,80],"athletes":[
            {"id":"A","points":[[20,20],[60,20]],"labels":[1,0]},
            {"id":"B","points":[[60,20],[20,20]],"labels":[1,0]}]}

    def test_valid_prompts(self):
        validate_prompts(self.prompt())

    def test_invalid_points(self):
        for value in ([100,20],[-1,20],[20,float("nan")]):
            p=self.prompt()
            p["athletes"][0]["points"][0]=value
            with self.assertRaises(ValueError): validate_prompts(p)

    def test_invalid_ids_and_frame(self):
        p=self.prompt()
        p["athletes"][1]["id"]="A"
        with self.assertRaises(ValueError): validate_prompts(p)
        p=self.prompt()
        p["source_frame_index"]=1
        with self.assertRaises(ValueError): validate_prompts(p)

    def test_no_positive(self):
        p=self.prompt()
        p["athletes"][0]["labels"]=[0,0]
        with self.assertRaises(ValueError): validate_prompts(p)

    def test_ragged_prompts(self):
        p=self.prompt()
        p["athletes"][1]["points"].append([30,20])
        p["athletes"][1]["labels"].append(0)
        with self.assertRaises(ValueError): validate_prompts(p)

    def test_bbox_empty_and_edges(self):
        mask=np.zeros((8,10),dtype=bool)
        self.assertIsNone(mask_bbox(mask))
        mask[0,0]=True
        mask[-1,-1]=True
        self.assertEqual(mask_bbox(mask),[0,0,10,8])

    def test_absent_first_object_does_not_renumber_second(self):
        logits=torch.tensor([[[[-5.0,-5.0]]],[[[5.0,5.0]]]])
        state={"obj_idx_to_id":{0:0,1:1},"output_dict":{
            "cond_frame_outputs":{},"non_cond_frame_outputs":{2:{"pred_masks":logits}}}}
        predictor=SimpleNamespace(inference_state=state,dataset=SimpleNamespace(frame=2))
        out=read_slot_logits(predictor)
        self.assertEqual(tuple(out.shape),(2,1,2))
        self.assertTrue((out[0]<0).all())
        self.assertTrue((out[1]>0).all())
        state["obj_idx_to_id"]={0:1,1:0}
        with self.assertRaises(RuntimeError): read_slot_logits(predictor)


if __name__ == "__main__": unittest.main()
