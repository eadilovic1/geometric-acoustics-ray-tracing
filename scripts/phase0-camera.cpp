#include "core/Camera.h"
#include "core/CameraController.h"
#include "core/IInputProvider.h"
#include "acoustics/AcousticSimulation.h"
#include <GLFW/glfw3.h>
#include <iostream>
struct Input : IInputProvider {
    int mode{};
    bool IsKeyDown(int k) const override { return k==GLFW_KEY_W; }
    bool IsKeyPressed(int k) const override { return k==mode; }
    bool IsMouseButtonDown(int) const override { return false; }
    bool IsMouseButtonPressed(int) const override { return false; }
    float GetMouseDeltaX() const override { return 10; }
    float GetMouseDeltaY() const override { return 0; }
    float GetMouseScrollDeltaY() const override { return 0; }
    bool IsMouseCaptured() const override { return true; }
    void SetMouseCaptured(bool) override {}
    bool ShouldBlockKeyboard() const override { return false; }
    bool ShouldBlockMouse() const override { return false; }
};
int main(){
    Input input;
    for(int key:{GLFW_KEY_F1,GLFW_KEY_F2,GLFW_KEY_F3}){
        Camera cam;
        StandardSceneCameraController controller(cam);
        input.mode=key;
        glm::vec3 player{0,1.5f,0}, dir{};
        float a=2,b=2,c=2,r=4,s=0;
        acoustics::Receiver listener;
        controller.Update(.1f,input,player,dir,0,a,b,c,r,s);
        listener.FollowCamera(cam);
        auto old=listener;
        input.mode=0;
        controller.Update(.1f,input,player,dir,0,a,b,c,r,s);
        listener.FollowCamera(cam);
        auto expected=key==GLFW_KEY_F3?cam.GetOrbitTarget():cam.GetPosition();
        float d=glm::distance(listener.headCenter,old.headCenter);
        if(!(d>.19f && d<.21f && glm::distance(expected,listener.headCenter)<1e-5f
            && glm::distance(old.forward,listener.forward)>.001f
            && glm::distance(cam.GetForward(),listener.forward)<1e-5f)) return 1;
        std::cout<<"PASS F"<<key-GLFW_KEY_F1+1<<" "<<d<<std::endl;
    }
}
