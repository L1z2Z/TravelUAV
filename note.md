

## travel_util.py preprocess_imgsp_uav()

- guided_prompt
Please pay attention to the obstacles in images and approach the object described below: The purple motorcycle is situated stationary at an intersection in a cityscape with tall buildings around, including a storefront with "Soca Sola" signage; nearby are billboards like "STORE NY", and "BLACK & WHITE," and road markings indicate crosswalks and lane divisions, while a partial view shows a police barricade marked "V.P.D.".

- sources[0][0]
{'from': 'human', 'value': 'Stage:take off\n\nPrevious displacement:0.0,0.0,-1.0\n\nCurrent position:0.0,0.0,0.0\n\nCurrent image:<image>\n\nInstruction:There is a target in the  front of uav. Using your front as the x-axis and your right as the y-axis, The target is at a yaw angle of 17.0 degrees from you. The purple motorcycle is situated stationary at an intersection in a cityscape with tall buildings around, including a storefront with "Soca Sola" signage; nearby are billboards like "STORE NY", and "BLACK & WHITE," and road markings indicate crosswalks and lane divisions, while a partial view shows a police barricade marked "V.P.D.". Please control the drone and find the target.', 'prompt': 'There is a target in the  front of uav. Using your front as the x-axis and your right as the y-axis, The target is at a yaw angle of 17.0 degrees from you. The purple motorcycle is situated stationary at an intersection in a cityscape with tall buildings around, including a storefront with "Soca Sola" signage; nearby are billboards like "STORE NY", and "BLACK & WHITE," and road markings indicate crosswalks and lane divisions, while a partial view shows a police barricade marked "V.P.D.". Please control the drone and find the target.'}

bash ModularEuropean.sh -windowed -ResX=1280 -ResY=720 -NoSound -NoVSync -GraphicsAdapter=0 -settings=/home/liz/TravelUAV/airsim_plugin/settings/30001/settings.json

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)