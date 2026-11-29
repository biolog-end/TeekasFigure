package dev.teekasfigure.smoke;
import net.minecraft.client.gl.Framebuffer;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL30;
import org.lwjgl.system.MemoryUtil;
import java.io.*;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
/** Pipes the rendered game view into ffmpeg at a constant frame rate paced by the wall clock. */
final class SceneRecorder {
    static final int FPS=30;
    private static final byte[] END=new byte[0];
    final int width,height;
    private final Process ffmpeg;
    private final ByteBuffer pixels;
    private final ArrayBlockingQueue<byte[]> queue=new ArrayBlockingQueue<>(16);
    private final Thread writer;
    private volatile IOException failure;
    private long start,written;
    /** canvas: the stage size in pixels to crop to, or null for the whole view. */
    SceneRecorder(Path out,int width,int height,int[] canvas)throws IOException{
        this.width=width;this.height=height;
        String crop=canvas==null?"":",crop="+canvas[0]+":"+canvas[1];
        ffmpeg=new ProcessBuilder(List.of("ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",width+"x"+height,"-r",String.valueOf(FPS),"-i","-",
                "-vf","vflip"+crop,"-c:v","h264_nvenc","-preset","p6","-rc","vbr","-cq","18","-b:v","0","-pix_fmt","yuv420p",out.toString()))
            .redirectOutput(ProcessBuilder.Redirect.DISCARD).redirectError(out.resolveSibling(out.getFileName()+".ffmpeg.log").toFile()).start();
        pixels=MemoryUtil.memAlloc(width*height*3);
        writer=new Thread(() -> {
            try(var pipe=new BufferedOutputStream(ffmpeg.getOutputStream(),1<<20)){
                for(byte[] frame=queue.take();frame!=END;frame=queue.take())pipe.write(frame);
            }catch(IOException e){failure=e;}catch(InterruptedException e){Thread.currentThread().interrupt();}
        },"TF scene recorder");
        writer.setDaemon(true);writer.start();
    }
    void begin(long nanoTime){start=nanoTime;}
    long frames(){return written;}
    /** On the render thread: the last finished frame, repeated as often as the clock is ahead of the file. */
    void capture(Framebuffer framebuffer)throws IOException,InterruptedException{
        if(failure!=null)throw failure;
        if(start==0 || framebuffer.textureWidth!=width || framebuffer.textureHeight!=height)return;
        long due=(System.nanoTime()-start)*FPS/1_000_000_000L+1;
        if(written>=due)return;
        GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER,framebuffer.fbo);
        GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT,1);
        GL11.glReadPixels(0,0,width,height,GL11.GL_RGB,GL11.GL_UNSIGNED_BYTE,pixels);
        GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER,0);
        byte[] frame=new byte[width*height*3];
        pixels.get(0,frame);
        for(;written<due;written++)queue.put(frame);
    }
    void finish()throws IOException,InterruptedException{
        queue.put(END);writer.join();MemoryUtil.memFree(pixels);
        if(failure!=null)throw failure;
        if(ffmpeg.waitFor()!=0)throw new IOException("ffmpeg exited with "+ffmpeg.exitValue());
    }
}
