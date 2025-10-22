# I use MOA

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import leastsq
from lmfit import Model
import matplotlib.pyplot as plt
import glob
import datetime
import pandas as pd
import sys
import pickle
plt.ion()

#sys.path.append('/home/miku/script/analyzer_db')
sys.path.append('/home/afasano/analyzer_db')
sys.path.append("/home/afasano/tomonaga/mkid_pylibs/") # in moa



def path_changer(path: str, old='/data/gb', new='/data.kiwi/gb') -> str:
    """Replace directory name"""
    return path.replace(old, new)


class DbKiwi:
    def __init__(self, db_raw):
        self.klistpath = path_changer(db_raw.klistpath)
        self.swppath = path_changer(db_raw.swppath)
        self.todpath = path_changer(db_raw.todpath)
        self.swppathlist = [path_changer(path) for path in db_raw.swppathlist]
        self.todpathlist = [path_changer(path) for path in db_raw.todpathlist]

from rhea_comm.lib_read_rhea import *
import mkid_pylibs as klib
from astropy.time import Time

from astropy.io import fits
import os

import astropy.units as u
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, Galactic, ICRS, FK5
import healpy as hp

#path2 = "/home/tomonaga/GroundBIRD/gbproc_cpp/build"
#sys.path.append(path2)
sys.path.append( '/home/gb/program/analysis/gbproc_cpp/build/' ) # e.g., in moa
import gbirdproc as gbp
from tqdm import tqdm
import os  # Import os to get the number of CPUs
from scipy.interpolate import interp1d


##ssh -L8000:localhost:8000 afasano@dodo.gb.iac.es # to access database from moa? or dodo?
##http://localhost:8000/test/

d = 14358 	# 14358 14359 14361 14362
#TODO automatize with rpm and FWHM, we want at least 3 points for FWHM
sampling_freq   = 1e3 # Hz  PARAMETER

downsample_size = 30 # number of points per downsampling, dt = downsample_size / 1kHz [seconds] 	YOU CAN CHANGE IT


fs = sampling_freq / downsample_size  # Sampling frequency in Hz


### LAUNCH ''BLINDY'' FROM  HERE

### data loading

#db = gbp.MeasDB(d)
db = DbKiwi(gbp.MeasDB(d))

kp = db.klistpath
GB = kp.split("/")[-1].split("_")[-1].split(".")[0] # GB02

data_path = db.swppath[0:31] # /data/gb/kiddata/20250128/
sys.path.append(data_path)

dir = glob.glob(db.swppath[0:43]) # /data/gb/kiddata/20250128/data_221020/
dir.sort()
#dir = np.array([dir[4]])
print(dir)

import json

for i, name in enumerate(dir):
    klist = gbp.KidsList(db.klistpath)
    swp = gbp.RheaSwpReader(db.swppath, klist.lofreq)
    swpd = np.array([gbp.SwpData(swp, int(i)) for i in range(len(klist.freq))])
    tod = gbp.RheaTodReader(db.todpath, klist.lofreq)
    todd = np.array([gbp.TodData(tod, int(i)) for i in range(len(klist.freq))])

data_list = {}

for i, name in enumerate(dir):
    data_list[name] = np.array([])
    data_list[name] = np.append(data_list[name], swpd)

for i, name in enumerate(dir):
    col = 6
    row = int(len(klist.kids_index) / col) + 1
    fig, ax = plt.subplots(row, col, figsize = (6.4 * col, 4.8 * row))
    ax_fl = ax.flatten()
    for j in range(len(klist.kids_index)):
        ax_fl[j].scatter(data_list[name][j].freq, np.abs(data_list[name][j].iq), s= 2)
        ylim = ax_fl[j].get_ylim()
        ax_fl[j].vlines(klist.lofreq + klist.kids_freq[j] * 1e6, 0, 1)
        ax_fl[j].set_ylim(ylim)
        ax_fl[j].set_title("KID_" + str(j))
        ax_fl[j].set_xlabel("frequency[Hz]")
        ax_fl[j].set_ylabel("|$S_{21}$|")
    plt.suptitle(name)
    plt.tight_layout()
#plt.savefig("multone_32_GB06.png", facecolor ="white", edgecolor="white")



#######################################################
#correction for cable delay

def S21(f, ampa, arga, tau):
    S21 = ampa*np.exp(1j*(-2.0*np.pi*f*tau+arga))
    return S21

data_fit = {}

for i, name in enumerate(dir):
    data_fit[name] = {}
    for j in range(len(klist.kids_index)):
        l = len(data_list[name][j].freq)
        df = data_list[name][j].freq[l - 1] - data_list[name][j].freq[l - 2]
        freq = data_list[name][j].freq
        IQ = data_list[name][j].iq
        model = Model(S21)
        model.make_params(verbose=False)
        model.set_param_hint('ampa', min = 1e-3, max = 3e-1)
        model.set_param_hint('arga')
        model.set_param_hint('tau')
        tau_init = 0.0
        eff = 0
        k = 0
        while k <= len(IQ) - 2:
            if np.abs(np.angle(IQ[k+1]) - np.angle(IQ[k])) > np.pi / 20.0:
                k += 1
            else:
                tau_init += -(np.angle(IQ[k+1])-np.angle(IQ[k]))/2.0/np.pi/df
                k+=1
                eff += 1
        tau_init /= eff
        result = model.fit(data = IQ, f = freq, ampa = np.average(np.abs(IQ)), arga=0.0, tau=tau_init)
        #print(result.fit_report())
        fit_para=result.best_values
        ampa = fit_para["ampa"]
        arga = fit_para["arga"]
        tau = fit_para["tau"]
        delay = S21(freq, ampa, arga, tau)        
        data_fit[name]["reso_" + str(j)] = {"ampa" : ampa, "arga" : arga, "tau" : tau, "freq" : freq, "IQ_data" : IQ, "delay" : delay, "IQ_fixed" : IQ/delay}


#plt.rcParams["font.size"]=20

for i, name in enumerate(dir):
        for j in range(len(klist.kids_index)):
            fig, ax = plt.subplots(1, 4, figsize=(6.4*4, 4.8))
            ax_fl = ax.flatten() 
            ax_fl[0].set_xlabel("I")
            ax_fl[0].set_ylabel("Q")
            ax_fl[0].scatter(data_fit[name]["reso_" + str(j)]["delay"].real, data_fit[name]["reso_" + str(j)]["delay"].imag, color ="r", label="delay", s = 2)
            ax_fl[0].scatter(data_fit[name]["reso_" + str(j)]["IQ_data"].real, data_fit[name]["reso_" + str(j)]["IQ_data"].imag, color="b", label="data", s = 2)
            ax_fl[0].legend(loc="upper right")
            ax_fl[0].axis("equal")
            #ax_fl[0].set_title("amp=" +  f'{(i/10):.1f}')
            phase_data=np.angle(data_fit[name]["reso_" + str(j)]["IQ_data"])
            phase_fit=np.angle(data_fit[name]["reso_" + str(j)]["delay"])
            ax_fl[1].scatter(freq, phase_data, color = "b", label="delay", s = 2)
            ax_fl[1].scatter(freq, phase_fit, color = "r", label="fit", s = 2)
            ax_fl[1].legend(loc="upper right")
            #ax_fl[1].set_title("amp=" + f'{(i/10):.1f}')            
            ax_fl[2].set_xlabel("I")
            ax_fl[2].set_ylabel("Q")
            ax_fl[2].scatter(data_fit[name]["reso_" + str(j)]["IQ_fixed"].real, data_fit[name]["reso_" + str(j)]["IQ_fixed"].imag, s = 2)
            ax_fl[2].axis("equal")
            #ax_fl[2].set_title("amp=" + f'{(i/10):.1f}')
            ax_fl[3].scatter(data_fit[name]["reso_" + str(j)]["freq"], np.abs(data_fit[name]["reso_" + str(j)]["IQ_fixed"]), s = 2)
            #ax_fl[3].set_title("amp=" + f'{(i/10):.1f}')
            #plt.savefig("ex_rewind.png")
            fig.suptitle("KID" + str(j))


#fitting circle

for i, name in enumerate(dir):
    for k in range(len(klist.kids_index)):
        argmin = 0
        len_arg = len( data_fit[name]["reso_" + str(k)]["freq"] )
        while data_fit[name]["reso_" + str(k)]["freq"][argmin] <= klist.kids_freq[k] * 1e6 + klist.lofreq:
            argmin += 1
            if argmin > len_arg -1 :
                print(f'>>> Problem with reso_{k}')
                argmin-=1
                break
        xmax = np.max(data_fit[name]["reso_" + str(k)]["IQ_fixed"].real)
        xmin = np.min(data_fit[name]["reso_" + str(k)]["IQ_fixed"].real)
        ymax = np.max(data_fit[name]["reso_" + str(k)]["IQ_fixed"].imag)
        ymin = np.min(data_fit[name]["reso_" + str(k)]["IQ_fixed"].imag)
        xc = (xmax + xmin)/2 #円の中心座標
        yc = (ymax + ymin)/2 #円の中心座標
        r = np.sqrt((data_fit[name]["reso_" + str(k)]["IQ_fixed"][argmin].real-xc)**2\
                    +(data_fit[name]["reso_" + str(k)]["IQ_fixed"][argmin].imag-yc)**2)
        #x_min = np.amin(data_fit[name]["reso_" + str(k)]["IQ_fixed"].real)
        #x_max = np.amax(data_fit[name]["reso_" + str(k)]["IQ_fixed"].real)
        #y_min = np.amin(data_fit[name]["reso_" + str(k)]["IQ_fixed"].imag)
        #y_max = np.amax(data_fit[name]["reso_" + str(k)]["IQ_fixed"].imag)
        #xc = (x_min + x_max) / 2.0
        #yc = (y_min + y_max) / 2.0
        #r = ((x_max - x_min) + (y_max - y_min))/4.0
        theta=np.linspace(0.0, 2.0*np.pi, 1000)        
        data_fit[name]["reso_" + str(k)].update(xc = xc, yc = yc, r = r)
        data_fit[name]["reso_" + str(k)]["amp"] = np.abs(data_fit[name]["reso_" + str(k)]["IQ_data"])        
        alpha = np.arctan2(yc, xc)
        data_fit[name]["reso_" + str(k)]["IQ_ori"] = (xc + 1j*yc - data_fit[name]["reso_" + str(k)]["IQ_fixed"]) * np.exp(-1j*alpha)


path_peak_search = "/"
#sys.path.append("/home/tomonaga/GroundBIRD/scripts_onsite/analyzer_db_new/analyzer_db/mkid_pylibs/")

sys.path.append("/home/afasano/tomonaga/mkid_pylibs/") # in moa

from peak_search import find_peaks

for i, name in enumerate(dir):
    fig, ax = plt.subplots(row, col, figsize=(6.4*col, 4.8*row))
    ax_fl = ax.flatten()
    for k in range(len(klist.kids_index)):
        f = data_fit[name]["reso_" + str(k)]["freq"]
        swp = np.abs(data_list[name][k].iq)
        kids = find_peaks(f, swp)   # index of the frequency resonance f and swp      
        ax_fl[k].plot(f,swp,'b-')
        #ax_fl[k].plot(f,tmp,'k-')
        #print(tmp)
        ax_fl[k].plot(f[kids],swp[kids],'ro')
        ax_fl[k].set_ylabel('ampl [a.u.]')
        ax_fl[k].set_xlabel('freq [MHz]')
        #ax_fl[k].set_xlim(4740, 4940)
        #ax_fl[k].axvline(x=flo,c='pink',ls=':')
        #ax_fl[k].axvline(x=flo+100,c='pink')
        #ax_fl[k].axvline(x=flo-100,c='pink')
        #for ix in f[[tmp]]:
        #    ax_fl[k].axvline(x=ix+3, c='black', ls=':')
        ax_fl[k].set_title(f"swp (found" + str(len(kids)) + "peaks)")
        xlim = ax_fl[k].get_xlim()
        #ax.set_xlim(4740, 4750)
        fig.tight_layout()
        
        data_fit[name]["reso_" + str(k)]["argrelmin"] = np.array(kids)


### visual inspection of the resonances
#arg_rel_min = [
#    [0],[0],[0,1],[0,1],[0],[0],
#    [0],[0,1],[0],[0],[0,1],[0],
#    [0],[0],[0],[0],[0],[0,1],
#    [0,1],[0],[0,1],[0],[0,1]]

#arg_min = [
#    0, 0, 0, 1, 0, 0,
#    0, 1, 0, 0, 1, 0,
#    0, 0, 0, 0, 0, 0,
#    1, 0, 1, 0, 1]

### simpler method

arg_rel_min = [[0] for _ in range(len(klist.kids_index))]

arg_min = np.ravel( arg_rel_min )

for i, name in enumerate(dir):
    for k, arglist in enumerate(arg_rel_min):
        data_fit[name]["reso_" + str(k)]["argrelmin"][arglist]


for i, name in enumerate(dir):
    for k, arglist in enumerate(arg_rel_min):
        data_fit[name]["reso_" + str(k)]["argrelmin"] = data_fit[name]["reso_" + str(k)]["argrelmin"][arglist]

for i, name in enumerate(dir):
    print(i)
    for k, arg in enumerate(arg_min):
        data_fit[name]["reso_" + str(k)]["argmin"] = data_fit[name]["reso_" + str(k)]["argrelmin"][arg]

for i, name in enumerate(dir):
    for k in range(len(klist.kids_index)):
        print(data_fit[name]["reso_" + str(k)]["freq"][data_fit[name]["reso_" + str(k)]["argrelmin"]])



def amp(f, ampa, arga, tau):
    amp = ampa * np.exp(1j * (arga - 2.0 * np.pi * f * tau))
    #plt.plot(f, np.abs(t21_new))
    return amp

#def (f, c, fr):
#    return 1 + c* (f - fr)

def reso_targ(f, c, fr, Qr, Qc, phi0):
    reso = 1. + c*(f - fr) - Qr / Qc * np.exp(1j * phi0) / (1.0 + 2j * Qr * (f - fr)/fr)
    return reso

def reso(f, fr, Qr, Qc, phi0):
    reso = - Qr / Qc * np.exp(1j * phi0) / (1.0 + 2j * Qr * (f - fr)/fr)
    return reso

for i, name in enumerate(dir):
    for k in range(len(klist.kids_index)):
        #model = Model(one)        
        par_val, par_min, par_max = {}, {}, {}
        for l, arg_num in enumerate(data_fit[name]["reso_" + str(k)]["argrelmin"]):
            if l == 0:
                model = Model(reso_targ, prefix = "reso" + str(l+1) + "_")
                par_val["reso1_c"] = 0.0
                par_min["reso1_c"] = None
                par_max["reso1_c"] = None
            else:
                model += Model(reso, prefix = "reso" + str(l+1) + "_")            
            par_val["reso" + str(l+1) + "_fr"] = data_fit[name]["reso_" + str(k)]["freq"][arg_num]
            par_val["reso" + str(l+1) + "_Qr"] = 10000
            par_val["reso" + str(l+1) + "_Qc"] = 20000
            par_val["reso" + str(l+1) + "_phi0"] = 0
            par_min["reso" + str(l+1) + "_fr"] = data_fit[name]["reso_" + str(k)]["freq"][arg_num] - 1e4
            par_min["reso" + str(l+1) + "_Qr"] = 3000
            par_min["reso" + str(l+1) + "_Qc"] = 3000
            par_min["reso" + str(l+1) + "_phi0"] = None
            par_max["reso" + str(l+1) + "_fr"] = data_fit[name]["reso_" + str(k)]["freq"][arg_num] + 1e4
            par_max["reso" + str(l+1) + "_Qr"] = 1e5
            par_max["reso" + str(l+1) + "_Qc"] = 1e5
            par_max["reso" + str(l+1) + "_phi0"] = None            
        model *= Model(amp, prefix="reso_")       
        par_val.update([
            ("reso_ampa" ,data_fit[name]["reso_" + str(k)]["ampa"]),
            ("reso_arga" ,data_fit[name]["reso_" + str(k)]["arga"]),
            ("reso_tau" ,data_fit[name]["reso_" + str(k)]["tau"])
        ])       
        par_min.update([
            ("reso_ampa" ,0.),
            ("reso_arga" ,None),
            ("reso_tau" ,None)
        ])        
        par_max.update([
            ("reso_ampa" ,1.),
            ("reso_arga" ,None),
            ("reso_tau" ,None)
        ])       
        #print(par_val)
        #print(name + "reso_" + str(k))       
        params = model.make_params(verbose=False)
        for para_name in model.param_names:
            params[para_name].set(
                value=par_val[para_name],
                min=par_min[para_name],
                max=par_max[para_name]
            )
        """
        argmin = 0
        while data_fit[name]["reso_" + str(k)]["freq"][argmin] <= kids_list["kids_freqs"][k] * 1e6 + kids_list["sg_freq"]:
            argmin += 1
        print(argmin)
        
        argnum = 0
        while 10 * np.log10(data_fit[name]["reso_" + str(k)]["amp"][argmin]/data_fit[name]["reso_" + str(k)]["amp"][argmin+argnum]) >= -0.4:
            argnum += 1
        """
        if len(data_fit[name]["reso_" + str(k)]["argrelmin"]) == 1:
            argmin = data_fit[name]["reso_" + str(k)]["argmin"]
        #print(argmin)
            range_min = 100
            range_max = 100
            if argmin - range_min < 0:
                range_min = argmin
            if argmin + range_max > len(data_fit[name]["reso_" + str(k)]["IQ_data"]):
                range_max = len(data_fit[name]["reso_" + str(k)]["IQ_data"]) - argmin - 1
            result = model.fit(data = data_fit[name]["reso_" + str(k)]["IQ_data"][argmin-range_min:argmin+range_max],\
                           f = data_fit[name]["reso_" + str(k)]["freq"][argmin-range_min:argmin+range_max],\
                           params=params)
        else:
            result = model.fit(data = data_fit[name]["reso_" + str(k)]["IQ_data"],\
                           f = data_fit[name]["reso_" + str(k)]["freq"],\
                           params=params)#print(result.fit_report())
        param_fit=result.best_values
        data_fit[name]["reso_" + str(k)]["reso_ampa"] = param_fit["reso_ampa"]
        data_fit[name]["reso_" + str(k)]["reso_arga"] = param_fit["reso_arga"]
        data_fit[name]["reso_" + str(k)]["reso_tau"] = param_fit["reso_tau"]
        data_fit[name]["reso_" + str(k)]["reso_c"] = param_fit["reso1_c"]
        for l, arg_num in enumerate(data_fit[name]["reso_" + str(k)]["argrelmin"]): 
            data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_fr"] = param_fit["reso" + str(l+1) + "_fr"]
            data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_Qr"] = param_fit["reso" + str(l+1) + "_Qr"]
            data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_Qc"] = param_fit["reso" + str(l+1) + "_Qc"]
            data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_phi0"] = param_fit["reso" + str(l+1) + "_phi0"]


data_fit[name]["reso_" + str(k)]["reso" + str(1) + "_fr"]

#plt.rcParams["font.size"] = 15
for i, name in enumerate(dir):
    fig, ax = plt.subplots(row, col, figsize=(6.4*col, 4.8*row))
    ax_fl = ax.flatten()
    for k in range(len(klist.kids_index)):
        for l, arg_num in enumerate(data_fit[name]["reso_" + str(k)]["argrelmin"]):
            if l == 0:
                fit = reso_targ(data_fit[name]["reso_" + str(k)]["freq"],
                        data_fit[name]["reso_" + str(k)]["reso_c"],
                        data_fit[name]["reso_" + str(k)]["reso1_fr"],
                        data_fit[name]["reso_" + str(k)]["reso1_Qr"],
                        data_fit[name]["reso_" + str(k)]["reso1_Qc"],
                        data_fit[name]["reso_" + str(k)]["reso1_phi0"])
            else:
                fit += reso(data_fit[name]["reso_" + str(k)]["freq"],
                        data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_fr"],
                        data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_Qr"],
                        data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_Qc"],
                        data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_phi0"])        
        fit *= amp(data_fit[name]["reso_" + str(k)]["freq"], data_fit[name]["reso_" + str(k)]["reso_ampa"], data_fit[name]["reso_" + str(k)]["reso_arga"], data_fit[name]["reso_" + str(k)]["reso_tau"])           
            #print("reso_" + str(l+1) + "_fr : " + str(data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_fr"]) + ", " +
            #      "reso_" + str(l+1) + "_Qr : " + str(data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_Qr"]) + ", " +
            #      "reso_" + str(l+1) + "_Qc : " + str(data_fit[name]["reso_" + str(k)]["reso" + str(l+1) + "_Qc"]))
        #ax_fl[k].subplot(1, 2, 1)
        ax_fl[k].plot(data_fit[name]["reso_" + str(k)]["freq"] / 1e9, np.abs(data_fit[name]["reso_" + str(k)]["IQ_data"]), color = "b", label = "data")
        ax_fl[k].plot(data_fit[name]["reso_" + str(k)]["freq"] / 1e9, np.abs(fit), color ="r", label = "fit")
        ax_fl[k].legend()
        ax_fl[k].set_xlabel("frequency(GHz)")
        ax_fl[k].set_ylabel("$S_{21}$")
        #plt.title(name + "_reso_" + str(k))
        #plt.savefig(name + "_reso_" + str(k) + ".png")
        """
        plt.subplot(1, 2, 2)
        plt.plot(fit.real, fit.imag, color = "r", label = "fit")
        plt.plot(data_fit[name]["reso_" + str(k)]["IQ_data"].real,data_fit[name]["reso_" + str(k)]["IQ_data"].imag, color = "b", label = "data")
        plt.axis("equal")
        plt.xlim(-0.2,0.2)
        plt.legend()
        plt.xlabel("I")
        plt.ylabel("Q")
        plt.tight_layout()
        """        
    plt.suptitle(name)
    plt.tight_layout()
    plt.savefig("fit.png", facecolor="white", edgecolor="white")
    #plt.savefig("IQ_fit_kid321_" + str(i) + ".png")

len(klist.blinds_freq)

data_tod_list = {}
start = {}
unixtime_az = {}
syncaz = {}
syncel = {}


for i, name in enumerate(dir):
    tod = gbp.RheaTodReader(glob.glob(name + "tod*")[0], klist.lofreq) ### ERROR
    todd = np.array([gbp.TodData(tod, int(i)) for i in range(len(klist.freq))]) ### ERROR
    data_tod_list[name] = todd    
    az = gbp.AzimuthReader(tod.starttime, tod.endtime)
    el = gbp.ElevationReader(tod.starttime, tod.endtime)
    #kid_data = np.angle(todd[0].iq)
    kid_sync_n = tod.syncnum
    #kid_sync_off = tod.syncoff
    #start[name] = kid_sync_n.searchsorted(0)
    #######################
    ## READ AZIMUTH DATA ##
    #######################
    print('read azimuth data')
    #path_reader = "/home/tomonaga/GroundBIRD/scripts_onsite/"
    #sys.path.append(path_reader)
    #az_path = "/data/data_GB/gb/logbdata/az_enc/2022/03/07/"
    #from azread.RotLog import RotLog
    #rot = RotLog('2023-0713-080000',
    #                '2023-0713-100000',
    #                #'2022-0307-183952',
    #                '%Y-%m%d-%H%M%S',
    #                angle_output_by_radian = True)    
    ################
    ## MERGE THEM ##
    ################
    print('merge them')
    syncaz = gbp.get_syncaz(az, tod, 41, False, False)
    syncel = gbp.get_syncel(el, tod, 41, False, False)
    unixtime_az = syncaz.time[syncaz.goodIndex[0]:] # there is a mismatch betweet az and el time ~1 s    #time, utime[name], kiddata, azdata[name] = merge_az(kid_data, kid_sync_n, kid_sync_off, az)


def getNearestValue(list, num):
    # リスト要素と対象値の差分を計算し最小値のインデックスを取得
    idx = np.abs(np.asarray(list) - num).argmin()
    return idx

def S21(f,ampa,arga,tau):
    S21 = ampa*np.exp(1j*(-2.0*np.pi*f*tau+arga))
    return S21

for i, name in enumerate(data_tod_list):
    for j in range(len(klist.kids_index)):
            l = arg_min[j] +1
            freq_on = klist.kids_freq[j] * 1e6 + klist.lofreq
            off_idx = getNearestValue(klist.blinds_freq, klist.kids_freq[j])
            #print(off_idx)
            #freq_off = kids_list["blinds_freqs"][off_idx + len()] * 1e6 + kids_list["sg_freq"]
            #print(freq_on - freq_off)            
            IQ_on_1k = data_tod_list[name][j].iq
            IQ_off_1k = data_tod_list[name][off_idx+len(klist.kids_index)].iq
            IQ_on_ave_1k = np.mean(np.abs(IQ_on_1k))
            IQ_off_ave_1k = np.mean(np.abs(IQ_off_1k))            
            IQ_on_norm_1k = IQ_on_1k / IQ_on_ave_1k
            IQ_off_norm_1k = IQ_off_1k / IQ_off_ave_1k
            dA_off_1k = np.abs(IQ_off_norm_1k) - np.mean(np.abs(IQ_off_norm_1k))
            A_on_norm_1k = np.abs(IQ_on_norm_1k) - dA_off_1k
            A_on_1k = A_on_norm_1k * IQ_on_ave_1k
            dphi_off_1k = np.arctan2(IQ_off_norm_1k.imag, IQ_off_norm_1k.real) - np.mean(np.arctan2(IQ_off_norm_1k.imag, IQ_off_norm_1k.real))
            phi_on_1k = np.arctan2(IQ_on_norm_1k.imag, IQ_on_norm_1k.real) - dphi_off_1k
            IQ_2ch_1k = A_on_1k * np.exp(1j * phi_on_1k)
            IQ_2ch_delay_1k = IQ_2ch_1k / S21(freq_on, data_fit[name]["reso_" + str(j)]["reso_ampa"], data_fit[name]["reso_" + str(j)]["reso_arga"], data_fit[name]["reso_" + str(j)]["reso_tau"])
            #print(len(IQ_2ch_delay_1k))
            IQ_2ch_rew_1k = (1.0 + data_fit[name]["reso_" + str(j)]["reso_c"] * (freq_on - data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_fr"]) - IQ_2ch_delay_1k)\
                / np.exp(1j * data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_phi0"]) / data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_Qr"] * data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_Qc"] -0.5
            #IQ_2ch_rew_1000s = (1.0 - IQ_2ch_delay_1000s) / np.exp(1j * data_fit[i]["phi0"]) / data_fit[i]["Qr"] * data_fit[i]["Qc"] -0.5
            IQ_delay_data = data_fit[name]["reso_" + str(j)]["IQ_data"] / S21(f = data_fit[name]["reso_" + str(j)]["freq"], ampa = data_fit[name]["reso_" + str(j)]["reso_ampa"], arga = data_fit[name]["reso_" + str(j)]["reso_arga"], tau = data_fit[name]["reso_" + str(j)]["reso_tau"])
            IQ_rew = (1.0 + data_fit[name]["reso_" + str(j)]["reso_c"] * (data_fit[name]["reso_" + str(j)]["freq"] - data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_fr"]) - IQ_delay_data)\
                / np.exp(1j * data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_phi0"]) * data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_Qc"] / data_fit[name]["reso_" + str(j)]["reso" + str(l) + "_Qr"] - 0.5
            data_fit[name]["reso_" + str(j)]["rate_1k"] =  data_tod_list[name][j].rate
            data_fit[name]["reso_" + str(j)]["IQ_fixed"] = IQ_rew            
            data_fit[name]["reso_" + str(j)]["tod_1k"] = IQ_2ch_rew_1k

### I,Q signal is stored in e.g.: data_fit[name]['reso_1']['tod_1k'] 
### I,Q data for the resonance fitting in e.g.: data_fit[name]['reso_1']['IQ_fixed'] 
### sampling rate in e.g.: data_fit[name]['reso_1']['rate_1k'] 

# to get the phase signal e.g.: np.angle( data_fit[name]['reso_1']['tod_1k']  )




# data_fit[name]['reso_0']['tod_1k']   # name is already saved, this is the TOD
# az.angle # azimuth angle [deg]
# el.angle # elevation angle [deg]

print(el.angle)


phase_signal = [
    np.angle(data_fit[name][f"reso_{j}"]['tod_1k']) 
    for j in range(len(klist.kids_index))
]
    
phase_signal = np.array(phase_signal)


#plt.figure()
#for j in range(len(klist.kids_index)):
#    plt.plot( phase_signal[j] - np.median( phase_signal[j] ) )


### filtering 

from scipy import signal

fs = 1000  # Sampling frequency
cutoff = 10  # Hz high-passfilter
order = 4

# Design filter (SOS method is most stable)
sos = signal.butter(order, cutoff / (fs/2), btype='high', output='sos')

# Extract phases and filter
phase_signal_filtered = [
    signal.sosfiltfilt(sos, np.angle(data_fit[name][f"reso_{j}"]['tod_1k']))
    for j in range(len(klist.kids_index))
]

#plt.figure()
#for j in range(len(klist.kids_index)):
#    plt.plot( phase_signal_filtered[j] )

    

### parelized
#from joblib import Parallel, delayed

#def filt(row):
#    return signal.sosfiltfilt(sos, row)

# n_jobs=-1 automatically uses all the cores available
#phase_signal_filtered = Parallel(n_jobs=-1)(
#    delayed(filt)(row) for row in phase_signal
#)
#phase_signal_filtered = np.array(phase_signal_filtered)

#import time
#from datetime import datetime

#t0 = time.time()
## your code here
#print("Start:", datetime.fromtimestamp(t0))

phase_signal_filtered = signal.sosfiltfilt(sos, np.angle(data_fit[name]["reso_0"]['tod_1k']))


#print("End:", datetime.fromtimestamp(time.time()))

#plt.figure()
#plt.plot(  abs(np.angle(data_fit[name]["reso_0"]['tod_1k']) - np.median(   np.angle(data_fit[name]["reso_0"]['tod_1k']) ) ))
#plt.plot( abs(phase_signal_filtered) )


####
# Example: phase_signal_filtered is 2D (n_kids, n_samples)
signal_to_check = phase_signal_filtered  # or any row/resonator

# Compute mean and std
mean_val = np.mean(signal_to_check)
std_val = np.std(signal_to_check)

# 3-sigma threshold
threshold = mean_val + 3 * std_val

# Detect spikes
spike_indices = np.where(signal_to_check > threshold)[0]
num_spikes = len(spike_indices)

print("Number of spikes:", num_spikes)

# Plot
plt.figure(figsize=(12,4))
plt.plot(np.arange(len(signal_to_check))/1000.,signal_to_check,'k', label='Signal')
plt.scatter(spike_indices/1000., signal_to_check[spike_indices], color='red', label='Spikes (3σ)')
plt.axhline(threshold, color='orange', linestyle='--', label='3σ threshold')
plt.xlabel('Time [s]')
plt.ylabel('Phase signal [rad]')
plt.legend()
plt.show()


################### END OF THE EXAMPLE
#### START OF THE LOOP


phase_signal = [
    np.angle(data_fit[name][f"reso_{j}"]['tod_1k']) 
    for j in range(len(klist.kids_index))
]
    
phase_signal = np.array(phase_signal)

### filtering 

from scipy import signal

fs = 1000  # Sampling frequency
cutoff = 10  # Hz high-passfilter
order = 4

# Design filter (SOS method is most stable)
sos = signal.butter(order, cutoff / (fs/2), btype='high', output='sos')

# Extract phases and filter
phase_signal_filtered = [
    signal.sosfiltfilt(sos, np.angle(data_fit[name][f"reso_{j}"]['tod_1k']))
    for j in range(len(klist.kids_index))
]

####
# Example: phase_signal_filtered is 2D (n_kids, n_samples)

for j in range(len(klist.kids_index)):
    signal_to_check = phase_signal_filtered[j]  # or any row/resonator

    # Compute mean and std
    mean_val = np.mean(signal_to_check)
    std_val = np.std(signal_to_check)

    # 3-sigma threshold
    threshold = mean_val + 3 * std_val

    # Detect spikes
    spike_indices = np.where(signal_to_check > threshold)[0]
    num_spikes = len(spike_indices)

    print(j)
    print("Number of spikes:", num_spikes)
    print('Number of spikes per minutes', num_spikes/60)

# Plot
plt.figure(figsize=(12,4))
plt.plot(np.arange(len(signal_to_check))/1000.,signal_to_check,'k', label='Signal')
plt.scatter(spike_indices/1000., signal_to_check[spike_indices], color='red', label='Spikes (3σ)')
plt.axhline(threshold, color='orange', linestyle='--', label='3σ threshold')
plt.xlabel('Time [s]')
plt.ylabel('Phase signal [rad]')
plt.legend()
plt.show()



num_spikes_per_minute = []
plt.figure()
for j in range(len(klist.kids_index)):
    signal_to_check = phase_signal_filtered[j]

    mean_val = np.mean(signal_to_check)
    std_val = np.std(signal_to_check)

    threshold = mean_val + 3 * std_val

    spike_indices = np.where(signal_to_check > threshold)[0]
    num_spikes = len(spike_indices)

    spikes_per_minute = num_spikes / 60
    num_spikes_per_minute.append(spikes_per_minute)

    print(f"KID{j} {spikes_per_minute:.2f} events/minute")

num_spikes_per_minute = np.array(num_spikes_per_minute)
print(f"Average events/minute: {np.mean(num_spikes_per_minute):.2f} ± {np.std(num_spikes_per_minute):.2f}")



